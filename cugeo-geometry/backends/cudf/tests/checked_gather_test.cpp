// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "checked_gather.hpp"

#include "api_boundary.hpp"

#include <rmm/mr/cuda_memory_resource.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cudf::detail;

namespace {

constexpr auto kStreamHandle = static_cast<std::uintptr_t>(0x8910);
constexpr auto kProjectedHandle = static_cast<std::uintptr_t>(0x7810);

enum class Event {
  retain_context,
  retain,
  enter,
  rows,
  allocate_narrowed,
  allocate_status,
  clear,
  launch,
  read,
  sync,
  sync_failed,
  gather,
  leave,
  destroy_result,
  destroy_status,
  destroy_narrowed,
  release,
  quarantine,
  release_context,
};

struct Fake final {
  std::vector<Event> events;
  std::uint64_t projected_rows{4};
  std::uint32_t device_status{};
  int fail_at{-1};
  int operation{};
  int sync_failures{};
  int fail_sync_call{-1};
  int sync_calls{};
  int enter_failures{};
  int leave_failures{};
  int destroy_buffer_failures{};
  int destroy_result_failures{};
  int release_failures{};
  int resource_retain_failures{};
  int context_retain_failures{};
  int context_release_failures{};
  bool malformed_allocation{};
  bool unknown_device_status{};
  bool gather_without_output{};
  bool gather_failure_with_output{};
  int live_buffers{};
  int live_results{};
  int resource_refs{};
  int context_refs{};
  int context_depth{};
  int retain_calls{};
  int release_calls{};
  int quarantine_calls{};
  std::uint32_t* pending_host_status{};
  CheckedGatherQuarantine* quarantined{};
  std::vector<std::int32_t> narrowed_values;
  rmm::mr::cuda_memory_resource* resource{};

  bool fail() noexcept { return operation++ == fail_at; }
} fake;

::cuda::stream_ref stream() {
  return ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(kStreamHandle)};
}

void expect_current() { assert(fake.context_depth == 1); }

cugeo_geometry_cudf_status retain_context(void* owner) noexcept {
  assert(owner == &fake);
  fake.events.push_back(Event::retain_context);
  if (fake.context_retain_failures-- > 0) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++fake.context_refs;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status release_context(void* owner) noexcept {
  assert(owner == &fake && fake.context_depth == 0);
  fake.events.push_back(Event::release_context);
  if (fake.context_release_failures-- > 0) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  assert(fake.context_refs > 0);
  --fake.context_refs;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status retain_resource(void* owner) noexcept {
  assert(owner == &fake);
  fake.events.push_back(Event::retain);
  ++fake.retain_calls;
  if (fake.resource_retain_failures-- > 0) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++fake.resource_refs;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status release_resource(void* owner) noexcept {
  assert(owner == &fake);
  expect_current();
  fake.events.push_back(Event::release);
  ++fake.release_calls;
  if (fake.release_failures-- > 0) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  assert(fake.resource_refs > 0);
  --fake.resource_refs;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status enter_primary(void* state) noexcept {
  assert(state == &fake && fake.context_depth == 0);
  fake.events.push_back(Event::enter);
  if (fake.enter_failures-- > 0) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  fake.context_depth = 1;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status leave_primary(void* state) noexcept {
  assert(state == &fake);
  expect_current();
  fake.events.push_back(Event::leave);
  fake.context_depth = 0;
  if (fake.leave_failures-- > 0) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

void quarantine(void* state, CheckedGatherQuarantine* closure) noexcept {
  assert(state == &fake && closure != nullptr && fake.quarantined == nullptr);
  fake.events.push_back(Event::quarantine);
  ++fake.quarantine_calls;
  fake.quarantined = closure;
}

CheckedGatherLifetimeOps const lifetime{
    retain_context, release_context,
    retain_resource, release_resource, enter_primary, leave_primary,
    quarantine,      &fake,            &fake,         &fake};

cugeo_geometry_cudf_status projected_rows(void const* projected,
                            std::uint64_t* output) noexcept {
  expect_current();
  assert(projected == reinterpret_cast<void const*>(kProjectedHandle));
  fake.events.push_back(Event::rows);
  if (fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  *output = fake.projected_rows;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status allocate(std::uint64_t bytes, std::size_t alignment,
                      ::cuda::stream_ref actual,
                      rmm::device_async_resource_ref resource,
                      GatherDeviceBuffer* output) noexcept {
  expect_current();
  assert(actual == stream());
  assert(resource == rmm::device_async_resource_ref{*fake.resource});
  assert(output != nullptr);
  auto const is_status = fake.events.back() == Event::allocate_narrowed;
  fake.events.push_back(is_status ? Event::allocate_status
                                  : Event::allocate_narrowed);
  if (fake.fail()) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  auto* memory = new (std::nothrow) std::byte[static_cast<std::size_t>(bytes)];
  if (memory == nullptr) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  *output = {memory, memory, bytes, bytes};
  ++fake.live_buffers;
  if (fake.malformed_allocation) output->capacity_bytes = bytes - 1;
  assert(alignment == alignof(std::int32_t) ||
         alignment == alignof(std::uint32_t));
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status destroy_buffer(GatherDeviceBuffer* buffer,
                            ::cuda::stream_ref actual) noexcept {
  expect_current();
  assert(actual == stream() && buffer != nullptr && buffer->owner != nullptr);
  auto const is_status = buffer->size_bytes == sizeof(std::uint32_t);
  fake.events.push_back(is_status ? Event::destroy_status
                                  : Event::destroy_narrowed);
  if (fake.destroy_buffer_failures-- > 0) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  delete[] static_cast<std::byte*>(buffer->owner);
  *buffer = {};
  --fake.live_buffers;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status clear_status(void* status, std::size_t bytes,
                          ::cuda::stream_ref actual) noexcept {
  expect_current();
  assert(actual == stream() && status != nullptr &&
         bytes == sizeof(std::uint32_t));
  fake.events.push_back(Event::clear);
  if (fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  fake.device_status = kDeviceGatherValid;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status launch(DeviceCheckedGatherRequest const& request, void* status,
                    ::cuda::stream_ref actual) noexcept {
  expect_current();
  assert(actual == stream() && status != nullptr);
  fake.events.push_back(Event::launch);
  if (fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  auto const* input = reinterpret_cast<std::uint64_t const*>(request.input);
  auto* output = reinterpret_cast<std::int32_t*>(request.output);
  fake.narrowed_values.clear();
  for (std::uint64_t row = 0; row < request.map_rows; ++row) {
    auto const value = input[row];
    if (value == std::numeric_limits<std::uint64_t>::max() ||
        value >= request.source_rows) {
      fake.device_status = kDeviceGatherInvalidIndex;
    } else {
      output[row] = static_cast<std::int32_t>(value);
      fake.narrowed_values.push_back(output[row]);
    }
  }
  if (fake.unknown_device_status) fake.device_status = 99;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status read_status(void const* status, std::uint32_t* output,
                         ::cuda::stream_ref actual) noexcept {
  expect_current();
  assert(actual == stream() && status != nullptr && output != nullptr);
  fake.events.push_back(Event::read);
  if (fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  *output = fake.device_status;
  fake.pending_host_status = output;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status synchronize(::cuda::stream_ref actual) noexcept {
  expect_current();
  assert(actual == stream());
  auto const sync_call = fake.sync_calls++;
  if (fake.sync_failures-- > 0 || sync_call == fake.fail_sync_call || fake.fail()) {
    fake.events.push_back(Event::sync_failed);
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  fake.events.push_back(Event::sync);
  if (fake.pending_host_status != nullptr) {
    [[maybe_unused]] auto const status = *fake.pending_host_status;
    fake.pending_host_status = nullptr;
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status gather(void const* projected, void const* narrowed,
                    std::int32_t rows, GatherBoundsPolicy bounds,
                    GatherNegativeIndexPolicy negative,
                    ::cuda::stream_ref actual,
                    rmm::device_async_resource_ref resource,
                    void** output) noexcept {
  expect_current();
  assert(actual == stream());
  assert(resource == rmm::device_async_resource_ref{*fake.resource});
  assert(projected == reinterpret_cast<void const*>(kProjectedHandle));
  assert(output != nullptr && rows >= 0 && ((rows == 0) == (narrowed == nullptr)));
  assert(bounds == GatherBoundsPolicy::dont_check);
  assert(negative == GatherNegativeIndexPolicy::not_allowed);
  fake.events.push_back(Event::gather);
  if (fake.fail()) {
    if (fake.gather_failure_with_output) {
      *output = new int{42};
      ++fake.live_results;
    }
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  if (!fake.gather_without_output) {
    *output = new int{42};
    ++fake.live_results;
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status destroy_gathered(void* output) noexcept {
  expect_current();
  assert(output != nullptr);
  fake.events.push_back(Event::destroy_result);
  if (fake.destroy_result_failures-- > 0) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  delete static_cast<int*>(output);
  --fake.live_results;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

NativeRelationalOps const ops{projected_rows, allocate, destroy_buffer,
                              clear_status, launch, read_status, synchronize,
                              gather, destroy_gathered, false};

CheckedGatherRequest request(std::uint64_t const* values,
                             std::uint64_t map_rows,
                             std::uint64_t source_rows = 4) {
  CheckedGatherRequest result{};
  result.source_rows = source_rows;
  result.map_rows = map_rows;
  result.result_rows = map_rows;
  result.map_value_bytes = map_rows * sizeof(std::uint64_t);
  result.map_values = reinterpret_cast<std::uintptr_t>(values);
  result.map_index_type = CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED64;
  result.source_side = CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT;
  result.map_side = CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT;
  result.source_domain = {0x12, 0x34};
  result.map_domain = result.source_domain;
  return result;
}

template <class F>
cugeo_geometry_cudf_status status(F&& operation) {
  try {
    operation();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  }
}

void reset(rmm::mr::cuda_memory_resource& resource) {
  assert(fake.live_buffers == 0 && fake.live_results == 0 &&
         fake.resource_refs == 0 && fake.context_depth == 0 &&
         fake.context_refs == 0 && fake.quarantined == nullptr);
  fake = {};
  fake.resource = &resource;
}

CheckedGatherResult run(CheckedGatherRequest const& value,
                        NativeRelationalOps const& selected_ops = ops,
                        CheckedGatherLifetimeOps const& selected_lifetime =
                            lifetime) {
  return execute_checked_gather(
      value, reinterpret_cast<void const*>(kProjectedHandle), stream(),
      rmm::device_async_resource_ref{*fake.resource}, selected_ops,
      selected_lifetime);
}

void recover_quarantine() {
  auto* closure = std::exchange(fake.quarantined, nullptr);
  assert(closure != nullptr);
  fake.sync_failures = fake.enter_failures = fake.leave_failures = 0;
  fake.destroy_buffer_failures = fake.destroy_result_failures = 0;
  fake.release_failures = fake.resource_retain_failures = 0;
  fake.context_retain_failures = 0;
  fake.context_release_failures = 0;
  fake.fail_at = -1;
  assert(retry_quarantined_checked_gather(closure));
}

// The ordering a caller's memory safety rests on, whatever else the
// sequence holds: a gather after a validation launch runs only once the
// device status was read back behind a successful synchronization; no buffer
// or result is destroyed before a successful synchronization after the last
// device work; the resource is released only after a successful
// synchronization after the last destroy and device work.
void assert_safe_ordering() {
  std::ptrdiff_t last_launch = -1;
  std::ptrdiff_t last_read = -1;
  std::ptrdiff_t last_work = -1;
  std::ptrdiff_t last_destroy = -1;
  std::ptrdiff_t last_sync = -1;
  for (std::ptrdiff_t i = 0; i != static_cast<std::ptrdiff_t>(fake.events.size()); ++i) {
    switch (fake.events[static_cast<std::size_t>(i)]) {
      case Event::launch:
        last_launch = last_work = i;
        break;
      case Event::read:
        last_read = last_work = i;
        break;
      case Event::clear:
        last_work = i;
        break;
      case Event::gather:
        assert(last_launch < 0 || (last_read > last_launch && last_sync > last_read));
        last_work = i;
        break;
      case Event::sync:
        last_sync = i;
        break;
      case Event::destroy_result:
      case Event::destroy_status:
      case Event::destroy_narrowed:
        assert(last_work < 0 || last_sync > last_work);
        last_destroy = i;
        break;
      case Event::release:
        assert(std::max(last_work, last_destroy) < 0 ||
               last_sync > std::max(last_work, last_destroy));
        break;
      default:
        break;
    }
  }
}

// A rollback, or a quarantine after its recovery: no buffer, result,
// resource or context reference remains, and the safety ordering held.
void assert_released(int expected_retain_calls = 1) {
  assert(fake.live_buffers == 0 && fake.live_results == 0 &&
         fake.resource_refs == 0 && fake.context_depth == 0 &&
         fake.context_refs == 0 && fake.quarantined == nullptr &&
         fake.retain_calls == expected_retain_calls);
  assert_safe_ordering();
}

void test_preflight() {
  auto empty = request(nullptr, 0, 0);
  auto checked = preflight_checked_gather(empty);
  assert(checked.source_rows == 0 && checked.map_rows == 0 &&
         checked.input_bytes == 0 && checked.narrowed_bytes == 0);

  auto const max = static_cast<std::uint64_t>(
      std::numeric_limits<std::int32_t>::max());
  auto boundary = request(reinterpret_cast<std::uint64_t const*>(0x1000),
                          max, max);
  boundary.map_value_bytes = max * sizeof(std::uint64_t);
  auto bounded = preflight_checked_gather(boundary);
  assert(bounded.source_rows == std::numeric_limits<std::int32_t>::max() &&
         bounded.map_rows == std::numeric_limits<std::int32_t>::max());

  for (int member = 0; member != 3; ++member) {
    auto bad = empty;
    if (member == 0) bad.source_rows = max + 1;
    if (member == 1) bad.map_rows = max + 1;
    if (member == 2) bad.result_rows = max + 1;
    assert(status([&] { (void)preflight_checked_gather(bad); }) ==
           CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  }
  assert(status([&] {
    (void)checked_gather_extent(std::numeric_limits<std::uint64_t>::max(), 2);
  }) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);

  auto expect = [&](cugeo_geometry_cudf_status expected, auto mutation) {
    auto bad = empty;
    mutation(bad);
    assert(status([&] { (void)preflight_checked_gather(bad); }) == expected);
  };
  expect(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
         [](auto& value) { value.map_index_type = CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED32; });
  expect(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
         [](auto& value) { value.map_nullable = 2; });
  expect(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
         [](auto& value) { value.map_nullable = 1; });
  expect(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
         [](auto& value) { value.map_value_bytes = 8; });
  expect(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, [](auto& value) { value.map_values = 1; });
  expect(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, [](auto& value) { value.result_rows = 1; });
  expect(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
         [](auto& value) { value.source_side = CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT + 1; });
  expect(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
         [](auto& value) { value.map_side = CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT; });
  expect(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
         [](auto& value) { value.source_domain = {}; });
  expect(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
         [](auto& value) { value.map_domain.lo ^= 1; });
  expect(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
         [](auto& value) { value.missing_sentinel_present = 2; });
  expect(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, [](auto& value) {
    value.missing_sentinel_present = 1;
    value.missing_sentinel = std::numeric_limits<std::uint64_t>::max();
  });
  expect(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, [](auto& value) { value.reserved = 1; });
  expect(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
         [](auto& value) { value.missing_sentinel = 1; });
}

void test_success(rmm::mr::cuda_memory_resource& resource) {
  reset(resource);
  std::array<std::uint64_t, 3> values{2, 0, 3};
  {
    auto result = run(request(values.data(), values.size()));
    assert(result && result.owner() != nullptr);
    auto moved = std::move(result);
    assert(!result && moved);
    assert(fake.live_results == 1 && fake.resource_refs == 1 && fake.context_refs == 1);
    assert(fake.narrowed_values == (std::vector<std::int32_t>{2, 0, 3}));
  }
  assert_released();

  reset(resource);
  fake.projected_rows = 0;
  { auto result = run(request(nullptr, 0, 0)); }
  assert_released();

  // An empty map is valid independently of source cardinality. It must skip
  // narrowing/status work while still asking libcudf for a zero-row result.
  reset(resource);
  {
    auto result = run(request(nullptr, 0, 4));
    assert(result && result.owner() != nullptr);
    assert(fake.live_buffers == 0 && fake.live_results == 1);
    assert(std::find(fake.events.begin(), fake.events.end(), Event::gather) !=
           fake.events.end());
    assert(std::find(fake.events.begin(), fake.events.end(), Event::launch) ==
           fake.events.end());
  }
  assert_released();
}

void test_move_assignment(rmm::mr::cuda_memory_resource& resource) {
  reset(resource);
  std::array<std::uint64_t, 2> values{0, 1};
  {
    auto destination = run(request(values.data(), values.size()));
    auto source = run(request(values.data(), values.size()));
    auto* const source_owner = source.owner();
    assert(destination && source && source_owner != nullptr);
    assert(fake.live_results == 2 && fake.resource_refs == 2 &&
           fake.context_refs == 2);

    destination = std::move(source);
    assert(!source && destination.owner() == source_owner);
    assert(fake.live_results == 1 && fake.resource_refs == 1 &&
           fake.context_refs == 1);

    auto const event_count = fake.events.size();
    auto* const self = &destination;
    destination = std::move(*self);
    assert(destination.owner() == source_owner);
    assert(fake.events.size() == event_count);
  }
  assert(std::count(fake.events.begin(), fake.events.end(),
                    Event::destroy_result) == 2);
  assert_released(2);
}

void test_operation_rollback(rmm::mr::cuda_memory_resource& resource) {
  std::array<std::uint64_t, 2> values{0, 1};
  for (int failure = 0; failure != 8; ++failure) {
    reset(resource);
    fake.fail_at = failure;
    assert(status([&] { (void)run(request(values.data(), values.size())); }) !=
           CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert_released();
  }

  reset(resource);
  fake.malformed_allocation = true;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert_released();

  reset(resource);
  fake.gather_failure_with_output = true;
  fake.fail_at = 7;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert_released();

  for (auto invalid : {std::uint64_t{3}, std::uint64_t{4},
                       std::numeric_limits<std::uint64_t>::max()}) {
    reset(resource);
    fake.projected_rows = 3;
    std::array map{std::uint64_t{0}, invalid};
    assert(status([&] { (void)run(request(map.data(), map.size(), 3)); }) ==
           CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
    assert(std::find(fake.events.begin(), fake.events.end(), Event::gather) ==
           fake.events.end());
    assert_released();
  }

  reset(resource);
  fake.projected_rows = 3;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  assert(std::find(fake.events.begin(), fake.events.end(), Event::gather) ==
         fake.events.end());
  assert_released();

  reset(resource);
  fake.unknown_device_status = true;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(std::find(fake.events.begin(), fake.events.end(), Event::gather) ==
         fake.events.end());
  assert_released();

  reset(resource);
  fake.gather_without_output = true;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert_released();
}

void test_sync_failures(rmm::mr::cuda_memory_resource& resource) {
  std::array<std::uint64_t, 2> values{0, 1};
  reset(resource);
  fake.sync_failures = 1;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.quarantine_calls == 0);
  assert_released();

  reset(resource);
  fake.sync_failures = 3;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.quarantine_calls == 1 && fake.live_buffers == 2 &&
         fake.resource_refs == 1 && fake.pending_host_status != nullptr);
  recover_quarantine();
  assert_released();

  // First synchronization during result retirement fails; the retirement
  // retries it and destroys nothing before a synchronization succeeds.
  reset(resource);
  {
    auto result = run(request(values.data(), values.size()));
    fake.sync_failures = 1;
  }
  auto first_destroy = std::find(fake.events.begin(), fake.events.end(),
                                 Event::destroy_result);
  assert(std::find(fake.events.begin(), first_destroy, Event::sync_failed) != first_destroy);
  assert(fake.quarantine_calls == 0);
  assert_released();

  reset(resource);
  {
    auto result = run(request(values.data(), values.size()));
    fake.sync_failures = 2;
  }
  assert(fake.quarantine_calls == 1 && fake.live_buffers == 2 &&
         fake.live_results == 1 && fake.resource_refs == 1 &&
         fake.context_refs == 1);
  recover_quarantine();
  assert_released();
}

void test_context_cleanup_and_post_destroy_sync(
    rmm::mr::cuda_memory_resource& resource) {
  std::array<std::uint64_t, 2> values{0, 1};
  reset(resource);
  fake.context_retain_failures = 1;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.context_refs == 0 && fake.resource_refs == 0 && fake.retain_calls == 0 &&
         fake.live_buffers == 0 && fake.context_depth == 0);

  reset(resource);
  fake.resource_retain_failures = 1;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.resource_refs == 0 && fake.context_refs == 0 &&
         fake.retain_calls == 1);

  reset(resource);
  fake.enter_failures = 3;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.quarantine_calls == 1 && fake.resource_refs == 1);
  recover_quarantine();
  assert_released();

  reset(resource);
  {
    auto result = run(request(values.data(), values.size()));
    fake.leave_failures = 1;
  }
  assert(fake.quarantine_calls == 1 && fake.live_buffers == 0 &&
         fake.live_results == 0 && fake.resource_refs == 0 &&
         fake.context_refs == 1);
  recover_quarantine();
  assert_released();

  reset(resource);
  fake.leave_failures = 1;
  assert(status([&] { (void)run(request(values.data(), values.size())); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.quarantine_calls == 1 && fake.live_buffers == 2 &&
         fake.live_results == 1 && fake.resource_refs == 1);
  recover_quarantine();
  assert_released();

  reset(resource);
  {
    auto result = run(request(values.data(), values.size()));
    fake.destroy_result_failures = 1;
  }
  assert(fake.quarantine_calls == 0);
  assert_released();

  reset(resource);
  {
    auto result = run(request(values.data(), values.size()));
    fake.destroy_result_failures = 2;
  }
  assert(fake.quarantine_calls == 1 && fake.live_results == 1 &&
         fake.live_buffers == 2 && fake.resource_refs == 1);
  recover_quarantine();
  assert_released();

  reset(resource);
  {
    auto result = run(request(values.data(), values.size()));
    fake.destroy_buffer_failures = 1;
  }
  assert(fake.quarantine_calls == 0);
  assert_released();

  reset(resource);
  {
    auto result = run(request(values.data(), values.size()));
    fake.release_failures = 2;
  }
  assert(fake.quarantine_calls == 1 && fake.resource_refs == 1);
  recover_quarantine();
  assert_released();
  assert(fake.retain_calls == 1);

  reset(resource);
  {
    auto result = run(request(values.data(), values.size()));
    fake.context_release_failures = 1;
  }
  assert(fake.quarantine_calls == 1 && fake.live_buffers == 0 &&
         fake.live_results == 0 && fake.resource_refs == 0 &&
         fake.context_refs == 1);
  recover_quarantine();
  assert_released();

  // Each synchronization of the result's retirement fails once in turn,
  // including the one after the asynchronous frees: it is retried, nothing is
  // destroyed or released before a synchronization succeeds
  // (assert_safe_ordering), so the frees cannot outlive their allocator.
  for (int retirement_sync = 0;; ++retirement_sync) {
    reset(resource);
    {
      auto result = run(request(values.data(), values.size()));
      fake.fail_sync_call = fake.sync_calls + retirement_sync;
    }
    auto const failed = std::count(fake.events.begin(), fake.events.end(), Event::sync_failed);
    assert(fake.quarantine_calls == 0);
    assert_released();
    if (failed == 0) {
      assert(retirement_sync >= 2);
      break;
    }
  }
}

void test_malformed_seams(rmm::mr::cuda_memory_resource& resource) {
  reset(resource);
  auto broken = ops;
  broken.gather = nullptr;
  assert(status([&] { (void)run(request(nullptr, 0, 0), broken); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.events.empty());

  auto bad_lifetime = lifetime;
  bad_lifetime.quarantine = nullptr;
  assert(status([&] {
    (void)run(request(nullptr, 0, 0), ops, bad_lifetime);
  }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.events.empty());
}

}

int main() {
  rmm::mr::cuda_memory_resource resource;
  fake.resource = &resource;
  test_preflight();
  test_success(resource);
  test_move_assignment(resource);
  test_operation_rollback(resource);
  test_sync_failures(resource);
  test_context_cleanup_and_post_destroy_sync(resource);
  test_malformed_seams(resource);
  return 0;
}
