// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exercises the production row-family read lifetime with delayed provider
// reads and failing fences. The SDK retirement contract keeps the retry token
// live on failure; the caller's ticket must keep its destination and scratch.
#include "stage_plan/stage_row_family_read.hpp"

#include <cugeo_geometry_cudf_interop_test_support/host_allocation.hpp>

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string_view>

namespace {
namespace interop = cugeo::geometry::cudf_interop;
namespace stage = cugeo::geometry::cudf::detail::stage;
using cugeo::geometry::cudf::detail::ProviderDeviceLeaseOwner;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo_geometry_cudf_interop_test_support::host_allocation::fail_allocations;

struct Pending;
struct RowMap final {
  Pending& state;
  std::size_t index{1};
  explicit RowMap(Pending& pending);
  ~RowMap();
};
struct Gathered final {
  Pending& state;
  std::array<std::uint8_t, 2> values{1, 3};
  explicit Gathered(Pending& pending);
  ~Gathered();
};
struct Pending final {
  interop::lease_ticket<Pending> retained;
  std::uint8_t* destination{};
  RowMap* rows{};
  Gathered* gathered{};
  bool rows_live{}, gathered_live{}, borrowed{}, copied{};
  bool fence_fails{};
  unsigned row_destructions{}, gather_destructions{}, successful_releases{};
  std::uint8_t observed{};
  Pending* token() noexcept {
    return this;
  }
  cugeo_geometry_cuda_status release(Pending* lease) noexcept {
    assert(lease == token());
    assert(rows_live && gathered_live);
    if (fence_fails) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
    *destination = gathered->values[rows->index];
    observed = *destination;
    copied = true;
    ++successful_releases;
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
  }
};
RowMap::RowMap(Pending& pending) : state(pending) { state.rows_live = true; }
RowMap::~RowMap() { state.rows_live = false; ++state.row_destructions; }
Gathered::Gathered(Pending& pending) : state(pending) { state.gathered_live = true; }
Gathered::~Gathered() { state.gathered_live = false; ++state.gather_destructions; }
struct Scratch final {
  std::shared_ptr<RowMap> rows;
  std::shared_ptr<Gathered> gathered;
};

std::uint8_t read(Pending& state, bool fail_read = false) {
  ProviderDeviceLeaseOwner<Pending> lease{
      {&state, [](void* p, Pending* token, cugeo_geometry_cuda_diagnostic*) noexcept {
        return static_cast<Pending*>(p)->release(token);
      }},
      {&state, [](void* p, interop::lease_ticket<Pending> ticket) noexcept {
        static_cast<Pending*>(p)->retained = std::move(ticket);
      }}};
  return stage::read_row_family(
      lease, {}, Scratch{},
      [&](Scratch& scratch) { scratch.rows = std::make_shared<RowMap>(state); },
      [&](Pending** out, cugeo_geometry_cuda_diagnostic*) noexcept {
        state.borrowed = true;
        *out = state.token();
        return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
      },
      [&](std::uint8_t& destination, Scratch& scratch) {
        scratch.gathered = std::make_shared<Gathered>(state);
        state.destination = &destination;
        state.rows = scratch.rows.get();
        state.gathered = scratch.gathered.get();
        fail_allocations = true;
        if (fail_read) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "injected family read failure");
      });
}

void retry(Pending& state) {
  assert(state.retained && state.retained->value == state.token());
  if (state.release(state.retained->value) == CUGEO_GEOMETRY_CUDA_SUCCESS) state.retained.reset();
}
void successful_fence_completes_the_read_before_storage_is_freed() {
  Pending state;
  auto const value = read(state);
  fail_allocations = false;
  assert(value == 3 && state.observed == 3 && state.copied);
  assert(!state.retained && !state.rows_live && !state.gathered_live);
  assert(state.row_destructions == 1 && state.gather_destructions == 1);
  assert(state.successful_releases == 1);
}
void failed_fences_retain_the_read_and_exact_token_until_completion() {
  Pending state;
  state.fence_fails = true;
  bool original_error = false;
  try {
    (void)read(state);
  } catch (StatusError const& error) {
    original_error = error.status() == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE &&
                     std::string_view(error.what()) == "release geometry storage";
  }
  fail_allocations = false;
  assert(original_error && state.borrowed && !state.copied);
  assert(state.retained && state.retained->value == state.token());
  assert(state.rows_live && state.gathered_live && state.row_destructions == 0 &&
         state.gather_destructions == 0);
  fail_allocations = true;
  retry(state);
  fail_allocations = false;
  assert(state.retained && state.rows_live && state.gathered_live && !state.copied);
  state.fence_fails = false;
  fail_allocations = true;
  retry(state);
  fail_allocations = false;
  assert(!state.retained && state.copied && state.observed == 3);
  assert(!state.rows_live && !state.gathered_live);
  assert(state.row_destructions == 1 && state.gather_destructions == 1);
  assert(state.successful_releases == 1);
}
void failed_cleanup_keeps_the_original_read_error() {
  Pending state;
  state.fence_fails = true;
  bool original_error = false;
  try {
    (void)read(state, true);
  } catch (StatusError const& error) {
    original_error = error.status() == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT &&
                     std::string_view(error.what()) == "injected family read failure";
  }
  fail_allocations = false;
  assert(original_error && state.retained && state.retained->value == state.token());
  assert(state.rows_live && state.gathered_live && !state.copied);
  state.fence_fails = false;
  retry(state);
  assert(state.copied && state.observed == 3 && !state.retained);
  assert(state.row_destructions == 1 && state.gather_destructions == 1);
}
void storage_refusal_precedes_borrow_and_work() {
  Pending state;
  bool refused = false;
  fail_allocations = true;
  try {
    (void)read(state);
  } catch (StatusError const& error) {
    refused = error.status() == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED &&
              std::string_view(error.what()) == "borrow geometry storage";
  }
  fail_allocations = false;
  assert(refused && !state.borrowed && !state.rows_live && !state.gathered_live);
  assert(!state.retained && !state.copied);
}
}

int main() {
  successful_fence_completes_the_read_before_storage_is_freed();
  std::puts("PASS successful delayed row-family read");
  failed_fences_retain_the_read_and_exact_token_until_completion();
  std::puts("PASS failed fences retain destination, scratch and exact retry token");
  failed_cleanup_keeps_the_original_read_error();
  std::puts("PASS original read error survives failed cleanup");
  storage_refusal_precedes_borrow_and_work();
  std::puts("PASS prepared storage refusal precedes borrow and work");
}
