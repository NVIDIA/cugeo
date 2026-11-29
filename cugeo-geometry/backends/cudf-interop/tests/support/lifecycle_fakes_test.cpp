// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the self-test of cugeo_geometry_cudf_interop_test_support/lifecycle_fakes.hpp:
// each fake operation records its event and value in call order, returns the
// status the State holds, copies the lease diagnostic truncated and
// terminated, records whether an observed lease owner was already empty, and
// records the quarantined lease.
// Does not own: the lifecycle owners driven over these fakes
// (tests/lifecycle_test.cpp).
#include "../check.hpp"
#include <cugeo_geometry_cudf_interop_test_support/lifecycle_fakes.hpp>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace interop = cugeo::geometry::cudf_interop;
using interop_test::require;
using namespace cugeo_geometry_cudf_interop_test_support::lifecycle;

void handle_releases_count_per_id() {
  State state;
  FakeHandle first{1}, second{2};
  const auto ops = handle_ops(state);
  ops.release(ops.state, &first);
  ops.release(ops.state, &second);
  ops.release(ops.state, &first);
  require(state.handle_releases[1] == 2 && state.handle_releases[2] == 1 && state.handle_releases[0] == 0,
          "handle releases count per id");
  require(state.events == std::vector{Event::handle_release, Event::handle_release, Event::handle_release},
          "each handle release is one event");
}

void cursor_ops_record_ids_and_return_the_cancel_status() {
  State state;
  state.cancel_status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  FakeCursor cursor{5};
  const auto ops = cursor_ops(state);
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require(ops.cancel(ops.state, &cursor, &diagnostic) == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "cancel returns cancel_status");
  ops.release(ops.state, &cursor);
  require(state.cancelled_cursors == std::vector<unsigned>{5} && state.released_cursors == std::vector<unsigned>{5},
          "cancel and release record the cursor id");
  require(state.events == std::vector{Event::cursor_cancel, Event::cursor_release}, "cursor events in call order");
}

void lease_release_returns_its_status_and_diagnostic() {
  State state;
  FakeLease lease{7};
  const auto ops = lease_ops(state);
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require(ops.release(ops.state, &lease, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS && diagnostic.message[0] == '\0',
          "a default lease release succeeds and writes no diagnostic");
  state.lease_status = CUGEO_GEOMETRY_CUDA_CAPACITY;
  state.lease_diagnostic = "retry later";
  require(ops.release(ops.state, &lease, &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY, "lease release returns lease_status");
  require(std::string{diagnostic.message} == "retry later", "lease release copies lease_diagnostic");
  const std::string long_message(sizeof(diagnostic.message) + 16, 'x');
  state.lease_diagnostic = long_message.c_str();
  ops.release(ops.state, &lease, &diagnostic);
  require(std::strlen(diagnostic.message) == sizeof(diagnostic.message) - 1,
          "a long diagnostic is truncated and terminated");
  require(state.released_leases == std::vector<unsigned>{7, 7, 7}, "lease releases record the id");
}

void lease_release_observes_the_owner() {
  State state;
  FakeLease lease{3};
  interop::lease_owner<FakeLease> owner{lease_ops(state), quarantine(state)};
  owner.acquire([&](FakeLease** output, cugeo_geometry_cuda_diagnostic*) noexcept {
    *output = &lease;
    return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  }, "borrow lease");
  state.observed_lease_owner = &owner;
  state.observed_lease_owner_empty = false;
  owner.release("release");
  require(state.observed_lease_owner_empty, "the owner is empty when the release runs");
  require(state.released_leases == std::vector<unsigned>{3}, "the owner released the lease once");
}

void quarantine_records_the_lease() {
  State state;
  FakeLease first{1}, second{2};
  const auto table = quarantine(state);
  auto first_ticket = std::make_unique<interop::lease_record<FakeLease>>();
  first_ticket->value = &first;
  table.take(table.state, std::move(first_ticket));
  auto second_ticket = std::make_unique<interop::lease_record<FakeLease>>();
  second_ticket->value = &second;
  table.take(table.state, std::move(second_ticket));
  require(state.quarantined == std::vector<FakeLease*>{&first, &second}, "quarantine records each lease");
  require(state.events == std::vector{Event::lease_quarantine, Event::lease_quarantine}, "quarantine events");
}

void write_diagnostic_ignores_null() {
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  write_diagnostic(&diagnostic, "kept");
  write_diagnostic(&diagnostic, nullptr);
  require(std::string{diagnostic.message} == "kept", "a null message leaves the diagnostic unchanged");
}
}  // namespace

int main() {
  const std::pair<const char*, std::function<void()>> cases[] = {
      {"handle_releases_count_per_id", handle_releases_count_per_id},
      {"cursor_ops_record_ids_and_return_the_cancel_status", cursor_ops_record_ids_and_return_the_cancel_status},
      {"lease_release_returns_its_status_and_diagnostic", lease_release_returns_its_status_and_diagnostic},
      {"lease_release_observes_the_owner", lease_release_observes_the_owner},
      {"quarantine_records_the_lease", quarantine_records_the_lease},
      {"write_diagnostic_ignores_null", write_diagnostic_ignores_null},
  };
  return interop_test::run_cases(cases);
}
