// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Fake operation tables for the lifecycle owners of
// cugeo/geometry/cudf_interop/runtime/lifecycle.hpp (handle_owner, cursor_owner,
// lease_owner and the policies built on them), for tests that drive the
// owners, or a consumer's failure policy, without the SDK.
//
// Handles, cursors and leases are plain records with an id. Every operation
// appends its Event to State::events and records the value it received:
// handle releases count per id (ids 0-7), cancelled, released and
// quarantined values are listed in call order. cancel_cursor returns
// State::cancel_status; release_lease returns State::lease_status and copies
// State::lease_diagnostic, when set, into the diagnostic. When
// State::observed_lease_owner is set, release_lease records whether that
// owner was already empty when the release ran. The tables hold a pointer to
// the State, which must outlive every owner built on them.
#pragma once

#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>
#include <cugeo/geometry/cuda/api.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace cugeo_geometry_cudf_interop_test_support::lifecycle {

struct FakeHandle final { unsigned id{}; };
struct FakeCursor final { unsigned id{}; };
struct FakeLease final { unsigned id{}; };

enum class Event { handle_release, cursor_cancel, cursor_release, lease_release, lease_quarantine };

struct State final {
  std::vector<Event> events;
  std::array<unsigned, 8> handle_releases{};
  cugeo_geometry_cuda_status cancel_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  cugeo_geometry_cuda_status lease_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  const char* lease_diagnostic{};
  std::vector<FakeLease*> quarantined;
  cugeo::geometry::cudf_interop::lease_ticket<FakeLease> retained;
  std::vector<unsigned> cancelled_cursors, released_cursors, released_leases;
  cugeo::geometry::cudf_interop::lease_owner<FakeLease>* observed_lease_owner{};
  bool observed_lease_owner_empty{};
};

// Copies `message`, truncated and terminated, into `diagnostic`; a null
// message leaves it unchanged.
inline void write_diagnostic(cugeo_geometry_cuda_diagnostic* diagnostic, const char* message) noexcept {
  if (message == nullptr) return;
  const auto size = std::min(std::strlen(message), sizeof(diagnostic->message) - 1);
  std::memcpy(diagnostic->message, message, size);
  diagnostic->message[size] = '\0';
}

namespace detail {
inline State& state_of(void* opaque) noexcept { return *static_cast<State*>(opaque); }
inline void release_handle(void* opaque, FakeHandle* handle) noexcept {
  auto& state = state_of(opaque);
  state.events.push_back(Event::handle_release);
  ++state.handle_releases.at(handle->id);
}
inline cugeo_geometry_cuda_status cancel_cursor(void* opaque, FakeCursor* cursor, cugeo_geometry_cuda_diagnostic*) noexcept {
  auto& state = state_of(opaque);
  state.events.push_back(Event::cursor_cancel);
  state.cancelled_cursors.push_back(cursor->id);
  return state.cancel_status;
}
inline void release_cursor(void* opaque, FakeCursor* cursor) noexcept {
  auto& state = state_of(opaque);
  state.events.push_back(Event::cursor_release);
  state.released_cursors.push_back(cursor->id);
}
inline cugeo_geometry_cuda_status release_lease(void* opaque, FakeLease* lease, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
  auto& state = state_of(opaque);
  state.events.push_back(Event::lease_release);
  state.released_leases.push_back(lease->id);
  if (state.observed_lease_owner) state.observed_lease_owner_empty = !*state.observed_lease_owner;
  write_diagnostic(diagnostic, state.lease_diagnostic);
  return state.lease_status;
}
inline void quarantine_lease(void* opaque, cugeo::geometry::cudf_interop::lease_ticket<FakeLease> ticket) noexcept {
  auto* lease = ticket->value;
  auto& state = state_of(opaque);
  state.events.push_back(Event::lease_quarantine);
  state.quarantined.push_back(lease);
  ticket->next = std::move(state.retained);
  state.retained = std::move(ticket);
}
}  // namespace detail

inline cugeo::geometry::cudf_interop::handle_ops<FakeHandle> handle_ops(State& state) noexcept {
  return {&state, detail::release_handle};
}
inline cugeo::geometry::cudf_interop::cursor_ops<FakeCursor> cursor_ops(State& state) noexcept {
  return {&state, detail::cancel_cursor, detail::release_cursor};
}
inline cugeo::geometry::cudf_interop::lease_ops<FakeLease> lease_ops(State& state) noexcept {
  return {&state, detail::release_lease};
}
inline cugeo::geometry::cudf_interop::lease_quarantine<FakeLease> quarantine(State& state) noexcept {
  return {&state, detail::quarantine_lease};
}

}  // namespace cugeo_geometry_cudf_interop_test_support::lifecycle
