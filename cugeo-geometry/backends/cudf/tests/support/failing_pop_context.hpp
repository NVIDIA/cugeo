// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Include once per test binary; injected primary-context pop faults use internal-linkage state.
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "sdk_identity.hpp"

#include "context_core.hpp"
#include "identity.hpp"
#include "native_context_state.hpp"
#include "native_ops.hpp"

#include <cuda.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory_resource>
#include <string>
#include <string_view>
#include <unistd.h>

namespace {

// The pops left before one reports a controlled fault; 0 changes none.
std::atomic<int> g_pops_before_failure{0};

CUresult pop_with_failure(CUcontext* popped, bool mismatch) {
  auto const status = cuCtxPopCurrent(popped);
  if (status != CUDA_SUCCESS || g_pops_before_failure.load() <= 0 ||
      --g_pops_before_failure != 0)
    return status;
  if (mismatch) {
    *popped = nullptr;
    return CUDA_SUCCESS;
  }
  // An error leaves the scope active: its destructor must still pop it.
  auto const restored = cuCtxPushCurrent(*popped);
  return restored == CUDA_SUCCESS ? CUDA_ERROR_INVALID_CONTEXT : restored;
}

CUresult failing_pop(CUcontext* popped) { return pop_with_failure(popped, false); }
[[maybe_unused]]
CUresult mismatched_pop(CUcontext* popped) { return pop_with_failure(popped, true); }

// A context created as cugeo_geometry_cudf_context_create creates one, on device 0 with no
// pinned host staging, whose native state uses the selected pop operation
// (failing_pop by default).
class FailingPopContext final {
 public:
  explicit FailingPopContext(CUresult (*pop)(CUcontext*) = failing_pop)
      : ops_{cugeo::geometry::cudf::detail::real_native_ops()} {
    constexpr std::uint64_t kMiB = 1024 * 1024;
    ops_.pop_current = pop;
    auto build = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
    auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    if (cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &build, &diag) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      std::cerr << "build identity handshake failed\n";
      std::exit(1);
    }
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_desc);
    descriptor.device_ordinal = 0;
    descriptor.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE;
    descriptor.process_id = static_cast<std::uint64_t>(::getpid());
    descriptor.maximum_rows = 1'000'000;
    descriptor.input_device_bytes = 64 * kMiB;
    descriptor.spatial_device_bytes = 16 * kMiB;
    descriptor.composite_device_bytes = 80 * kMiB + 16;
    descriptor.spatial_provider = {reinterpret_cast<std::uint8_t const*>(CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER),
                                   std::string_view{CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER}.size()};
    descriptor.spatial_profile = {reinterpret_cast<std::uint8_t const*>(CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE),
                                  std::string_view{CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE}.size()};
    descriptor.spatial_qualification_digest = cugeo::geometry::cudf::test::spatial_qualification_digest();
    descriptor.complete_backend_digest = build.complete_backend_digest;
    state_ = static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(
        cugeo::geometry::cudf::detail::create_native_state_for_test(descriptor, ops_));
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
    info.device_ordinal = descriptor.device_ordinal;
    info.pinned_host_policy = descriptor.pinned_host_policy;
    info.process_id = descriptor.process_id;
    info.maximum_rows = descriptor.maximum_rows;
    info.input_device_bytes = descriptor.input_device_bytes;
    info.spatial_device_bytes = descriptor.spatial_device_bytes;
    info.composite_device_bytes = descriptor.composite_device_bytes;
    info.cuda_context = reinterpret_cast<std::uintptr_t>(state_->cuda_context());
    info.execution_stream = reinterpret_cast<std::uintptr_t>(state_->execution_stream());
    info.context_identity = cugeo::geometry::cudf::detail::next_identity();
    info.spatial_qualification_digest = descriptor.spatial_qualification_digest;
    info.complete_backend_digest = descriptor.complete_backend_digest;
    value = cugeo::geometry::cudf::detail::allocate_object<cugeo_geometry_cudf_context>(
        std::pmr::get_default_resource(), info, state_,
        cugeo::geometry::cudf::detail::destroy_native_state_for_test);
    state_->publish();
  }
  FailingPopContext(FailingPopContext const&) = delete;
  FailingPopContext& operator=(FailingPopContext const&) = delete;
  ~FailingPopContext() { cugeo_geometry_cudf_context_release(value); }

  std::uint64_t live_inputs() const {
    return state_->memory().telemetry().live_input_reservations;
  }

  cugeo_geometry_cudf_context* value{};

 private:
  cugeo::geometry::cudf::detail::NativeOps ops_;
  cugeo::geometry::cudf::detail::NativeContextState* state_{};
};

// A call's status, and whether it wrote a handle to any of its outputs.
struct Publication final {
  cugeo_geometry_cudf_status status;
  bool published;
};

// Runs `call` with the n-th primary-context pop reporting the selected
// operation's injected fault: a CUDA error or a successful pop with the wrong
// reported identity. Tries n = 1, 2, ... until a call makes fewer than n pops.
// A call with an injected fault must return a status other than CUGEO_GEOMETRY_CUDF_SUCCESS,
// publish nothing and preserve the context's input reservations. The last call
// must succeed and publish; `release` releases its output with faults disabled.
// `expect(condition, message)` checks one condition.
template <class Expect, class Call, class Release>
void publication_failures(FailingPopContext const& context, std::string const& label,
                          Expect&& expect, Call&& call, Release&& release) {
  auto const inputs = context.live_inputs();
  for (int at = 1;; ++at) {
    g_pops_before_failure = at;
    Publication const result = call();
    if (g_pops_before_failure.exchange(0) != 0) {
      expect(result.status == CUGEO_GEOMETRY_CUDF_SUCCESS && result.published,
             label + " with no failing pop succeeds and publishes");
      release();
      expect(at > 1, label + " pops the primary context");
      expect(context.live_inputs() == inputs, label + " leaves the input envelope as it was");
      std::cout << label << ": " << at - 1 << " failing pops checked\n";
      return;
    }
    auto const where = " at pop " + std::to_string(at);
    expect(result.status != CUGEO_GEOMETRY_CUDF_SUCCESS, label + " fails" + where);
    expect(!result.published, label + " publishes nothing" + where);
    expect(context.live_inputs() == inputs, label + " holds no input storage" + where);
  }
}

}
