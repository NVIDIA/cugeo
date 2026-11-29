// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the failure class of every SDK status, what check and throw_sdk
// raise, against the classes contracts/failure.hpp documents, and the status
// the SDK allocator bridge returns for each allocation failure.
// Does not own: an engine's mapping of a class to its own errors.
#include "check.hpp"
#include <cugeo/geometry/cudf_interop/contracts/failure.hpp>
#include <cugeo/geometry/cudf_interop/runtime/resource.hpp>
#include <rmm/detail/error.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstring>
#include <functional>
#include <iterator>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace interop = cugeo::geometry::cudf_interop;
using interop::failure;
using interop_test::require;

// Each SDK status with the class its meaning in cugeo/geometry/cuda/api.h gives it,
// written by hand: the oracle classify and the generated status_classes are
// tested against, so a changed row of
// backends/cuda/contracts/status-classes.toml fails here until this
// list changes with it.
const std::vector<std::pair<cugeo_geometry_cuda_status, failure>> kStatuses{
    {CUGEO_GEOMETRY_CUDA_SUCCESS, failure::internal},
    {CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, failure::invalid_input},
    {CUGEO_GEOMETRY_CUDA_CAPACITY, failure::resource_limit},
    {CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, failure::device_failure},
    {CUGEO_GEOMETRY_CUDA_UNSUPPORTED, failure::missing_capability},
    {CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, failure::internal},
    {CUGEO_GEOMETRY_CUDA_CANCELLED, failure::cancelled},
    {CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION, failure::missing_capability},
    {CUGEO_GEOMETRY_CUDA_WRONG_OWNER, failure::internal},
    {CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED, failure::resource_limit},
    {CUGEO_GEOMETRY_CUDA_NOT_READY, failure::internal},
    {CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, failure::evaluation_error},
    {CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS, failure::evaluation_error},
    {CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE, failure::evaluation_error},
    {CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED, failure::evaluation_error},
    {CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED, failure::evaluation_error},
};

cugeo_geometry_cuda_diagnostic diagnostic_with(const char* message) {
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  std::strncpy(diagnostic.message, message, sizeof(diagnostic.message) - 1);
  return diagnostic;
}

// The expected class of status; fails for a status kStatuses omits.
failure expected_class(cugeo_geometry_cuda_status status, const std::string& name) {
  for (auto [code, expected] : kStatuses)
    if (code == status) return expected;
  require(false, name + " has an expected class");
  return failure::internal;
}

// kStatuses lists exactly the statuses of cugeo/geometry/cuda/api.h (status_classes,
// whose completeness the build's tools/abi_mirrors.py checks against the header).
void expectations_list_each_status_once() {
  require(std::size(interop::status_classes) == kStatuses.size(), "one expected class per SDK status");
  for (auto [status, name, kind] : interop::status_classes) {
    auto listed = std::count_if(kStatuses.begin(), kStatuses.end(),
                                [status](auto const& entry) { return entry.first == status; });
    require(listed == 1, std::string{name} + " is listed once");
  }
}

void classify_each_status() {
  for (auto [status, name, kind] : interop::status_classes) {
    auto expected = expected_class(status, name);
    require(interop::classify(status) == expected, std::string{name} + " class");
    require(kind == expected, std::string{name} + " class in status_classes");
  }
  static_assert(interop::classify(CUGEO_GEOMETRY_CUDA_CAPACITY) == failure::resource_limit);
}

void unknown_statuses_are_internal() {
  for (cugeo_geometry_cuda_status status : {cugeo_geometry_cuda_status{-1}, cugeo_geometry_cuda_status{4}, cugeo_geometry_cuda_status{INT_MAX}}) {
    bool defined = false;
    for (auto row : interop::status_classes) defined |= row.status == status;
    if (defined) continue;
    require(interop::classify(status) == failure::internal, "unknown status " + std::to_string(status));
  }
  cugeo_geometry_cuda_status past = 0;
  for (auto row : interop::status_classes) past = std::max(past, row.status + 1);
  require(interop::classify(past) == failure::internal, "the status past the last one is internal");
}

void no_status_is_unsupported_meaning() {
  for (auto row : interop::status_classes)
    require(interop::classify(row.status) != failure::unsupported_meaning,
            "SDK statuses are never unsupported meaning");
}

void throw_sdk_carries_status_class_and_message() {
  for (auto [status, name, kind] : interop::status_classes) {
    auto expected = expected_class(status, name);
    try {
      interop::throw_sdk(status, diagnostic_with("SDK detail"), "decode probe column");
    } catch (const interop::error& raised) {
      require(raised.sdk_status() == status && raised.kind() == expected, "error carries its status and class");
      require(std::string{raised.what()} == "decode probe column: SDK detail", "message names subject and detail");
      continue;
    }
    require(false, "throw_sdk throws");
  }
}

void messages_without_detail_or_subject() {
  auto subject_only = [] {
    interop::throw_sdk(CUGEO_GEOMETRY_CUDA_CAPACITY, cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(), "pair page");
  };
  auto detail_only = [] { interop::throw_sdk(CUGEO_GEOMETRY_CUDA_CAPACITY, diagnostic_with("budget exhausted"), ""); };
  for (auto [raise, expected] : {std::pair<std::function<void()>, const char*>{subject_only, "pair page"},
                                 {detail_only, "budget exhausted"}}) {
    try {
      raise();
    } catch (const std::runtime_error& raised) {
      require(std::string{raised.what()} == expected, std::string{"message "} + expected);
      continue;
    }
    require(false, "throw_sdk throws");
  }
}

void unterminated_diagnostic_is_bounded() {
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  std::memset(diagnostic.message, 'x', sizeof(diagnostic.message));
  try {
    interop::throw_sdk(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, diagnostic, "s");
  } catch (const interop::error& raised) {
    require(std::strlen(raised.what()) == 3 + sizeof(diagnostic.message), "the message stops at the buffer end");
    return;
  }
  require(false, "throw_sdk throws");
}

void check_returns_only_on_success() {
  interop::check(CUGEO_GEOMETRY_CUDA_SUCCESS, diagnostic_with("ignored"), "success");
  for (auto [status, name, kind] : interop::status_classes) {
    if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
    auto expected = expected_class(status, name);
    try {
      interop::check(status, diagnostic_with("refused"), "call");
    } catch (const interop::error& raised) {
      require(raised.sdk_status() == status && raised.kind() == expected, "check raises the status");
      continue;
    }
    require(false, "check throws for status " + std::to_string(status));
  }
}
// A device resource whose every allocation runs allocate, behind RMM's
// callback resource.
interop::device_resource failing_resource(std::function<void*()> allocate) {
  return rmm::mr::callback_memory_resource(
      [allocate = std::move(allocate)](std::size_t, auto, void*) { return allocate(); },
      [](void*, std::size_t, auto, void*) {});
}

// One 256-byte allocation through the SDK allocator callback; output starts
// non-null so the test sees the callback clear it.
cugeo_geometry_cuda_status allocate_through_bridge(interop::device_resource resource, void** output) {
  interop::sdk_allocator allocator(std::move(resource));
  auto* descriptor = allocator.descriptor();
  static char sentinel;
  *output = &sentinel;
  return descriptor->allocate(descriptor->user_data, 256, 256, nullptr, output);
}

// CUDA allocation errors injected through RMM_CUDA_TRY_ALLOC. RMM's
// documented kinds are rmm::out_of_memory for cudaErrorMemoryAllocation and
// rmm::bad_alloc for any other code; exhaustion is a resource limit and every
// other allocation error a device failure.
void rmm_allocation_errors_by_kind() {
  const std::vector<std::pair<cudaError_t, cugeo_geometry_cuda_status>> cases{
      {cudaErrorMemoryAllocation, CUGEO_GEOMETRY_CUDA_CAPACITY},
      {cudaErrorIllegalAddress, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR},
      {cudaErrorInvalidConfiguration, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR},
  };
  for (auto [code, expected] : cases) {
    const std::string name = cudaGetErrorName(code);
    auto inject = [code]() -> void* {
      RMM_CUDA_TRY_ALLOC(code, 256);
      return nullptr;
    };
    bool exhaustion_kind = false;
    try {
      inject();
    } catch (const rmm::out_of_memory&) {
      exhaustion_kind = true;
    } catch (const rmm::bad_alloc&) {
    }
    require(exhaustion_kind == (expected == CUGEO_GEOMETRY_CUDA_CAPACITY), name + " raises its documented RMM kind");
    void* output = nullptr;
    auto status = allocate_through_bridge(failing_resource(inject), &output);
    require(status == expected, name + " status");
    require(interop::classify(status) ==
                (expected == CUGEO_GEOMETRY_CUDA_CAPACITY ? failure::resource_limit : failure::device_failure),
            name + " failure class");
    require(output == nullptr, name + " leaves the output null");
  }
}

// A std::bad_alloc from outside RMM and a null pointer are exhaustion.
void plain_bad_alloc_and_null_are_capacity() {
  const std::vector<std::pair<const char*, std::function<void*()>>> cases{
      {"std::bad_alloc", []() -> void* { throw std::bad_alloc{}; }},
      {"null pointer", []() -> void* { return nullptr; }},
  };
  for (auto& [name, allocate] : cases) {
    void* output = nullptr;
    require(allocate_through_bridge(failing_resource(allocate), &output) == CUGEO_GEOMETRY_CUDA_CAPACITY,
            std::string{name} + " status");
    require(output == nullptr, std::string{name} + " leaves the output null");
  }
}
} // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> cases{
      {"expectations_list_each_status_once", expectations_list_each_status_once},
      {"classify_each_status", classify_each_status},
      {"unknown_statuses_are_internal", unknown_statuses_are_internal},
      {"no_status_is_unsupported_meaning", no_status_is_unsupported_meaning},
      {"throw_sdk_carries_status_class_and_message", throw_sdk_carries_status_class_and_message},
      {"messages_without_detail_or_subject", messages_without_detail_or_subject},
      {"unterminated_diagnostic_is_bounded", unterminated_diagnostic_is_bounded},
      {"check_returns_only_on_success", check_returns_only_on_success},
      {"rmm_allocation_errors_by_kind", rmm_allocation_errors_by_kind},
      {"plain_bad_alloc_and_null_are_capacity", plain_bad_alloc_and_null_are_capacity},
  };
  return interop_test::run_cases(cases);
}
