// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Pins the cugeo_geometry_cudf_status and message each cudf-interop owner failure raises
// through ProviderFailure. The owners' retirement order, cancellation and
// quarantine are tested in backends/cudf-interop/tests/lifecycle_test.cpp.
#include "provider_lifecycle.hpp"
#include "sdk_status_expectations.hpp"

#include <cugeo_geometry_cudf_interop_test_support/lifecycle_fakes.hpp>
#include <cugeo_geometry_cudf_interop_test_support/host_allocation.hpp>

#include <cassert>
#include <functional>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::ProviderCursorOwner;
using cugeo::geometry::cudf::detail::ProviderDeviceLeaseOwner;
using cugeo::geometry::cudf::detail::ProviderFailure;
using cugeo::geometry::cudf::detail::ProviderHandleOwner;
using cugeo::geometry::cudf::detail::StatusError;

using namespace cugeo_geometry_cudf_interop_test_support::lifecycle;

void expect_status_error(std::function<void()> const& raise,
                         cugeo_geometry_cudf_status expected, std::string_view message)
{
  try {
    raise();
  } catch (StatusError const& error) {
    assert(error.status() == expected);
    assert(std::string_view{error.what()} == message);
    return;
  }
  assert(false);
}

// Every SDK status, and a value the enum does not define, raises the
// cugeo_geometry_cudf_status sdk_status_expectations.hpp expects in the policy's context:
// ProviderFailure the spatial context.
template <typename Policy>
void policy_maps_each_sdk_status(sdk_status_expectations::Context context)
{
  std::vector<cugeo_geometry_cuda_status> statuses;
  for (auto const& row : cugeo::geometry::cudf::detail::kSdkStatusRows) statuses.push_back(row.status);
  statuses.push_back(cugeo_geometry_cuda_status{4});
  for (auto const status : statuses) {
    auto const expected = sdk_status_expectations::expected(status, context);
    auto detail = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    write_diagnostic(&detail, "provider detail");
    expect_status_error([&] { Policy::raise(status, detail, "subject"); }, expected,
                        "provider detail");
    expect_status_error(
        [&] { Policy::raise(status, cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(), "subject"); },
        expected, "subject");
  }
}

void acquire_failures_raise_the_mapped_status()
{
  State state;
  FakeHandle handle;
  FakeCursor cursor;
  FakeLease lease;
  expect_status_error(
      [&] {
        ProviderHandleOwner<FakeHandle> owner{handle_ops(state)};
        owner.acquire(
            [&handle](FakeHandle** output, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
              *output = &handle;
              write_diagnostic(diagnostic, "provider rejected owned output");
              return static_cast<cugeo_geometry_cuda_status>(CUGEO_GEOMETRY_CUDA_STALE_RESOURCE);
            },
            "acquire provider handle");
      },
      CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "provider rejected owned output");
  expect_status_error(
      [&] {
        ProviderHandleOwner<FakeHandle> owner{handle_ops(state)};
        owner.acquire(
            [](FakeHandle**, cugeo_geometry_cuda_diagnostic*) noexcept {
              return static_cast<cugeo_geometry_cuda_status>(CUGEO_GEOMETRY_CUDA_SUCCESS);
            },
            "provider returned no handle");
      },
      CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "provider returned no handle");
  expect_status_error(
      [&] {
        ProviderCursorOwner<FakeCursor> owner{cursor_ops(state)};
        owner.acquire(
            [&cursor](FakeCursor** output, cugeo_geometry_cuda_diagnostic*) noexcept {
              *output = &cursor;
              return static_cast<cugeo_geometry_cuda_status>(CUGEO_GEOMETRY_CUDA_CAPACITY);
            },
            "open provider cursor");
      },
      CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "open provider cursor");
  expect_status_error(
      [&] {
        ProviderDeviceLeaseOwner<FakeLease> owner{lease_ops(state),
                                                  quarantine(state)};
        owner.acquire(
            [&lease](FakeLease** output, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
              *output = &lease;
              write_diagnostic(diagnostic, "borrow failed");
              return static_cast<cugeo_geometry_cuda_status>(CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION);
            },
            "borrow provider lease");
      },
      CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, "borrow failed");
}

void cursor_completion_failures_raise_the_mapped_status()
{
  State state;
  FakeCursor cursor;
  expect_status_error(
      [&] {
        ProviderCursorOwner<FakeCursor> owner{cursor_ops(state), &cursor};
        auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        write_diagnostic(&diagnostic, "cursor of another context");
        owner.mark_done(CUGEO_GEOMETRY_CUDA_WRONG_OWNER, true, diagnostic,
                        "inspect cursor");
      },
      CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "cursor of another context");
  expect_status_error(
      [&] {
        ProviderCursorOwner<FakeCursor> owner{cursor_ops(state), &cursor};
        owner.mark_done(CUGEO_GEOMETRY_CUDA_SUCCESS, false, cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(),
                        "cursor did not report DONE");
      },
      CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "cursor did not report DONE");
}

void lease_release_failures_raise_the_mapped_status()
{
  FakeLease lease;
  {
    State state;
    state.lease_status = CUGEO_GEOMETRY_CUDA_CAPACITY;
    state.lease_diagnostic = "provider retained retry token";
    expect_status_error(
        [&] {
          ProviderDeviceLeaseOwner<FakeLease> owner{
              lease_ops(state), quarantine(state)};
          owner.acquire([&](FakeLease** output, cugeo_geometry_cuda_diagnostic*) noexcept {
            *output = &lease;
            return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
          }, "borrow lease");
          owner.release("release bounded provider lease");
        },
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "provider retained retry token");
    assert(state.quarantined == std::vector<FakeLease*>{&lease});
  }
  {
    State state;
    state.lease_status = CUGEO_GEOMETRY_CUDA_WRONG_OWNER;
    expect_status_error(
        [&] {
          ProviderDeviceLeaseOwner<FakeLease> owner{
              lease_ops(state), quarantine(state)};
          owner.acquire([&](FakeLease** output, cugeo_geometry_cuda_diagnostic*) noexcept {
            *output = &lease;
            return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
          }, "borrow lease");
          owner.release("release lease owned by another context");
        },
        CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "release lease owned by another context");
    assert(state.quarantined == std::vector<FakeLease*>{&lease});
  }
}

void lease_storage_failure_preserves_the_native_policy_and_retry_token()
{
  namespace interop = cugeo::geometry::cudf_interop;
  using cugeo_geometry_cudf_interop_test_support::host_allocation::fail_allocations;
  struct Retained final {
    interop::lease_ticket<FakeLease> ticket;
    bool release_fails = true;
    unsigned released{};
  } retained;
  FakeLease value;
  bool borrowed = false;
  auto const ops = interop::lease_ops<FakeLease>{
      &retained, [](void* state, FakeLease*, cugeo_geometry_cuda_diagnostic*) noexcept {
        auto& leases = *static_cast<Retained*>(state);
        if (leases.release_fails) return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_DEVICE_ERROR};
        ++leases.released;
        return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
      }};
  ProviderDeviceLeaseOwner<FakeLease> owner{
      ops, {&retained, [](void* state, interop::lease_ticket<FakeLease> ticket) noexcept {
        static_cast<Retained*>(state)->ticket = std::move(ticket);
      }}};
  auto const acquire = [&](FakeLease** output, cugeo_geometry_cuda_diagnostic*) noexcept {
    borrowed = true;
    *output = &value;
    return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  };
  bool refused = false;
  fail_allocations = true;
  try {
    owner.acquire(acquire, "reserve provider lease");
  } catch (StatusError const& error) {
    refused = error.status() == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED;
  } catch (...) {
    fail_allocations = false;
    throw;
  }
  fail_allocations = false;
  assert(refused && !borrowed && !owner && !retained.ticket);
  owner.acquire(acquire, "borrow provider lease");
  bool failed_release = false;
  fail_allocations = true;
  try {
    owner.release("release provider lease");
  } catch (StatusError const& error) {
    failed_release = error.status() == sdk_status_expectations::expected(
        CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, &cugeo::geometry::cudf::detail::SdkStatusMap::spatial);
  } catch (...) {
    fail_allocations = false;
    throw;
  }
  fail_allocations = false;
  assert(failed_release && !owner && retained.ticket && retained.ticket->value == &value);
  retained.release_fails = false;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  assert(ops.release(ops.state, retained.ticket->value, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  retained.ticket.reset();
  assert(retained.released == 1);
}

}

int main()
{
  lease_storage_failure_preserves_the_native_policy_and_retry_token();
  policy_maps_each_sdk_status<ProviderFailure>(&cugeo::geometry::cudf::detail::SdkStatusMap::spatial);
  acquire_failures_raise_the_mapped_status();
  cursor_completion_failures_raise_the_mapped_status();
  lease_release_failures_raise_the_mapped_status();
}
