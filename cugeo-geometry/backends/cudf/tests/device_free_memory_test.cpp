// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "device_memory_limit.hpp"
#include "device_memory_limit_state.hpp"
#include "device_memory_pool.hpp"
#include "native_context_state.hpp"
#include "spatial_child_allocator.hpp"
#include "cugeo/geometry/cudf/api.h"
#include "spill_store.hpp"
#include "status_classes.hpp"
#include "support/native_test_context.hpp"

#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::read_device_free_bytes;

// One controlled SDK reading.
struct Reading {
  cugeo_geometry_cuda_status status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  cugeo_geometry_cuda_device_free_memory memory{};
} reading;

cugeo_geometry_cuda_status controlled(cugeo_geometry_cuda_device_free_memory* memory, cugeo_geometry_cuda_diagnostic*) {
  if (reading.status == CUGEO_GEOMETRY_CUDA_SUCCESS) *memory = reading.memory;
  return reading.status;
}

cugeo_geometry_cuda_device_free_memory integrated_memory() {
  cugeo_geometry_cuda_device_free_memory memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_free_memory);
  memory.integrated = 1;
  memory.driver_free_bytes = 50;
  memory.driver_total_bytes = 400;
  memory.allocatable_bytes = 370;
  return memory;
}

// The budgets size from the SDK's allocatable figure, not the driver's free
// figure.
void reads_the_allocatable_figure() {
  reading = {CUGEO_GEOMETRY_CUDA_SUCCESS, integrated_memory()};
  std::uint64_t free_bytes{99};
  assert(read_device_free_bytes(free_bytes, controlled) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  assert(free_bytes == 370);
  reading.memory.allocatable_bytes = 0;
  assert(read_device_free_bytes(free_bytes, controlled) == CUGEO_GEOMETRY_CUDA_SUCCESS && free_bytes == 0);
}

void reports_the_sdk_failure() {
  for (auto const status : {CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, CUGEO_GEOMETRY_CUDA_CAPACITY}) {
    reading = {status, integrated_memory()};
    std::uint64_t free_bytes{99};
    assert(read_device_free_bytes(free_bytes, controlled) == status);
    assert(free_bytes == 99);
  }
}

// A reading that fails fails the sizing with its class, never as a room of 0
// (contracts/device-memory.md).
void classifies_a_failed_reading() {
  reading = {CUGEO_GEOMETRY_CUDA_SUCCESS, integrated_memory()};
  assert(cugeo::geometry::cudf::detail::device_free_bytes(controlled) == 370);
  for (auto const& [status, expected] : {std::pair{CUGEO_GEOMETRY_CUDA_CAPACITY, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED},
                                        std::pair{CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}}) {
    reading = {status, integrated_memory()};
    bool thrown = false;
    try {
      static_cast<void>(cugeo::geometry::cudf::detail::device_free_bytes(controlled));
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      thrown = error.status() == expected;
    }
    assert(thrown);
  }
}

constexpr char kCap[] = "CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES";

std::uint64_t read(cugeo_geometry_cuda_device_free_memory memory) {
  reading = {CUGEO_GEOMETRY_CUDA_SUCCESS, memory};
  std::uint64_t free_bytes{99};
  assert(read_device_free_bytes(free_bytes, controlled) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  return free_bytes;
}

cugeo_geometry_cuda_device_free_memory discrete_memory(std::uint64_t free_bytes) {
  cugeo_geometry_cuda_device_free_memory memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_free_memory);
  memory.driver_free_bytes = free_bytes;
  memory.driver_total_bytes = 400;
  memory.allocatable_bytes = free_bytes;
  return memory;
}

// The cap lowers the SDK's reading to at most its value and raises none, on
// a discrete and an integrated device alike; unset, it changes nothing.
void the_cap_only_lowers_the_reading() {
  assert(setenv(kCap, "120", 1) == 0);
  assert(read(discrete_memory(50)) == 50);
  assert(read(discrete_memory(200)) == 120);
  assert(read(integrated_memory()) == 120);
  assert(setenv(kCap, "0", 1) == 0);
  assert(read(integrated_memory()) == 0);
  assert(setenv(kCap, "18446744073709551615", 1) == 0);
  assert(read(discrete_memory(200)) == 200);
  assert(unsetenv(kCap) == 0);
  assert(read(discrete_memory(200)) == 200);
  assert(read(integrated_memory()) == 370);
}

// A malformed cap is never read as no cap: the reading fails, and the
// device's free bytes are refused naming the variable.
void a_malformed_cap_is_refused() {
  for (char const* value : {"", "12x", "-1", " 12", "0x10", "18446744073709551616"}) {
    assert(setenv(kCap, value, 1) == 0);
    reading = {CUGEO_GEOMETRY_CUDA_SUCCESS, discrete_memory(50)};
    std::uint64_t free_bytes{99};
    assert(read_device_free_bytes(free_bytes, controlled) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    assert(free_bytes == 99);
    bool named = false;
    try {
      static_cast<void>(cugeo::geometry::cudf::detail::device_free_bytes(controlled));
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      named = error.status() == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && std::strstr(error.what(), kCap) != nullptr;
    }
    assert(named);
    cugeo_geometry_cudf_diagnostic diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(cugeo_geometry_cudf_device_free_get(0, &free_bytes, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert(diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert(std::strstr(diag.message, kCap) != nullptr);
  }
  assert(unsetenv(kCap) == 0);
}

// A context validates the cap once, when it is created: a malformed cap
// refuses the context naming the variable, a valid one creates it.
void a_context_refuses_a_malformed_cap() {
  cugeo_geometry_cudf_context* context{};
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(setenv(kCap, "12x", 1) == 0);
  assert(cugeo::geometry::cudf::test::try_create_native_context({}, &context, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(context == nullptr && diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(std::strstr(diag.message, kCap) != nullptr);
  assert(setenv(kCap, "18446744073709551615", 1) == 0);
  diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(cugeo::geometry::cudf::test::try_create_native_context({}, &context, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(context != nullptr);
  cugeo_geometry_cudf_context_release(context);
  assert(unsetenv(kCap) == 0);
}

cugeo_geometry_cudf_diagnostic diagnostic() {
  cugeo_geometry_cudf_diagnostic result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  return result;
}

// Memory moves between readings, so the live check compares what does not:
// one reading per call, the attribute the SDK's reading follows, and the
// bound of a reading.
void reads_device_zero() {
  int expected{};
  assert(cudaDeviceGetAttribute(&expected, cudaDevAttrIntegrated, 0) == cudaSuccess);
  auto const queries = cugeo::geometry::cudf::detail::device_free_queries();
  std::uint64_t free_bytes{};
  auto diag = diagnostic();
  assert(cugeo_geometry_cudf_device_free_get(0, &free_bytes, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(diag.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(cugeo::geometry::cudf::detail::device_free_queries() == queries + 1);

  CUdevice device{};
  CUcontext primary{};
  assert(cuDeviceGet(&device, 0) == CUDA_SUCCESS);
  assert(cuDevicePrimaryCtxRetain(&primary, device) == CUDA_SUCCESS);
  assert(cuCtxPushCurrent(primary) == CUDA_SUCCESS);
  cugeo_geometry_cuda_device_free_memory memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_free_memory);
  cugeo_geometry_cuda_diagnostic sdk_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  assert(cugeo_geometry_cuda_device_free_memory_get(&memory, &sdk_diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  CUcontext popped{};
  assert(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == primary);
  assert(cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS);
  std::printf("integrated %d, cugeo_geometry_cudf_device_free_get %llu, SDK allocatable %llu, driver free %llu of %llu\n",
              expected, static_cast<unsigned long long>(free_bytes),
              static_cast<unsigned long long>(memory.allocatable_bytes),
              static_cast<unsigned long long>(memory.driver_free_bytes),
              static_cast<unsigned long long>(memory.driver_total_bytes));
  assert(memory.integrated == (expected != 0 ? 1U : 0U));
  if (expected == 0) assert(memory.allocatable_bytes == memory.driver_free_bytes);
  // A reading is at most the device's memory, or on an integrated device the
  // host's.
  cugeo_geometry_cuda_host_memory host = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_host_memory);
  auto const bound = expected != 0 && cugeo_geometry_cuda_host_memory_get(&host, nullptr) == CUGEO_GEOMETRY_CUDA_SUCCESS
                       ? std::max(memory.driver_total_bytes, host.total_bytes)
                       : memory.driver_total_bytes;
  assert(free_bytes <= bound);

  int devices{};
  assert(cudaGetDeviceCount(&devices) == cudaSuccess);
  diag = diagnostic();
  free_bytes = 99;
  assert(cugeo_geometry_cudf_device_free_get(devices, &free_bytes, &diag) == CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH);
  assert(free_bytes == 0 && diag.status == CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH);
}

constexpr char kIntegrated[] = "CUGEO_GEOMETRY_CUDF_TEST_DEVICE_INTEGRATED";
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

cugeo_geometry_cuda_device_free_memory sized_memory(std::uint64_t total, std::uint64_t allocatable) {
  auto memory = integrated_memory();
  memory.driver_total_bytes = total;
  memory.driver_free_bytes = allocatable / 2;
  memory.allocatable_bytes = allocatable;
  return memory;
}

std::uint64_t bound(std::uint64_t requested) {
  return cugeo::geometry::cudf::detail::integrated_device_limit(requested, controlled);
}

// The bound is the allocatable reading (capped by the test cap) less
// max(total / 8, 2 GiB), at least 1 GiB, and a smaller requested limit
// stands.
void bounds_an_integrated_device() {
  reading = {CUGEO_GEOMETRY_CUDA_SUCCESS, sized_memory(64 * kGiB, 40 * kGiB)};
  auto const queries = cugeo::geometry::cudf::detail::device_free_queries();
  assert(bound(0) == 32 * kGiB);
  assert(cugeo::geometry::cudf::detail::device_free_queries() == queries + 1);
  assert(bound(16 * kGiB) == 16 * kGiB);
  assert(bound(48 * kGiB) == 32 * kGiB);
  reading.memory = sized_memory(8 * kGiB, 7 * kGiB);
  assert(bound(0) == 5 * kGiB);
  reading.memory = sized_memory(64 * kGiB, 9 * kGiB);
  assert(bound(0) == kGiB);
  reading.memory = sized_memory(64 * kGiB, 4 * kGiB);
  assert(bound(0) == kGiB);
  assert(cugeo::geometry::cudf::detail::host_memory_reserve(64 * kGiB) == 8 * kGiB);
  assert(cugeo::geometry::cudf::detail::host_memory_reserve(8 * kGiB) == 2 * kGiB);
  assert(setenv(kCap, "21474836480", 1) == 0);
  reading.memory = sized_memory(64 * kGiB, 40 * kGiB);
  assert(bound(0) == 12 * kGiB);
  assert(unsetenv(kCap) == 0);
  for (auto const status : {CUGEO_GEOMETRY_CUDA_CAPACITY, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR}) {
    reading = {status, integrated_memory()};
    try {
      static_cast<void>(bound(0));
      assert(false);
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      assert(error.status() == cugeo::geometry::cudf::detail::map_spatial_status(status));
    }
  }
}

void the_integrated_hook_is_one_or_unset() {
  assert(unsetenv(kIntegrated) == 0);
  assert(!cugeo::geometry::cudf::detail::device_integrated_override());
  assert(setenv(kIntegrated, "1", 1) == 0);
  assert(cugeo::geometry::cudf::detail::device_integrated_override());
  for (auto const* value : {"", "0", "2", "yes", "1 "}) {
    assert(setenv(kIntegrated, value, 1) == 0);
    try {
      static_cast<void>(cugeo::geometry::cudf::detail::device_integrated_override());
      assert(false);
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      assert(error.status() == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
      assert(std::strstr(error.what(), kIntegrated) != nullptr);
    }
    cugeo_geometry_cudf_context* context{};
    auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(cugeo::geometry::cudf::test::try_create_native_context({}, &context, &diag) ==
           CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert(context == nullptr && std::strstr(diag.message, kIntegrated) != nullptr);
  }
  assert(unsetenv(kIntegrated) == 0);
}

std::uint64_t context_limit(std::uint64_t requested, cugeo_geometry_cudf_context** output) {
  cugeo::geometry::cudf::test::NativeContextResources resources;
  resources.device_memory_limit_bytes = requested;
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const status = cugeo::geometry::cudf::test::try_create_native_context(resources, output, &diag);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::fprintf(stderr, "context: %d %s\n", status, diag.message);
  assert(status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(cugeo_geometry_cudf_context_get_device_memory(*output, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  return info.limit_bytes;
}

// Device 0 taken as integrated, its reading capped 2 GiB above the reserve:
// a context without a limit is limited to 2 GiB and refuses a child
// allocation past it with CUGEO_GEOMETRY_CUDA_CAPACITY (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED); a 1 GiB
// limit stands, a 4 GiB one is bounded; unset, a discrete device's context
// has no limit and an integrated one's has the same bound. Returns false,
// having checked nothing, when device 0 has under the reserve plus 3 GiB
// free.
bool bounds_a_context_on_device_zero() {
  int integrated{};
  assert(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0) == cudaSuccess);
  std::size_t free_bytes{};
  std::size_t total_bytes{};
  assert(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
  auto const reserve = cugeo::geometry::cudf::detail::host_memory_reserve(total_bytes);
  if (free_bytes < reserve + 3 * kGiB) {
    std::printf("SKIP bounds_a_context_on_device_zero: device 0 has %llu bytes free, under the "
                "%llu byte reserve plus 3 GiB\n",
                static_cast<unsigned long long>(free_bytes),
                static_cast<unsigned long long>(reserve));
    return false;
  }
  assert(setenv(kCap, std::to_string(reserve + 2 * kGiB).c_str(), 1) == 0);
  assert(setenv(kIntegrated, "1", 1) == 0);
  cugeo_geometry_cudf_context* context{};
  assert(context_limit(0, &context) == 2 * kGiB);
  {
    auto const& native =
        *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context->native_state());
    CUdevice device{};
    CUcontext primary{};
    assert(cuDeviceGet(&device, 0) == CUDA_SUCCESS);
    assert(cuDevicePrimaryCtxRetain(&primary, device) == CUDA_SUCCESS);
    assert(cuCtxPushCurrent(primary) == CUDA_SUCCESS);
    {
      cugeo::geometry::cudf::detail::SpatialChildAllocator child{native.device_memory()};
      auto const& callbacks = child.callbacks();
      void* out = nullptr;
      auto const refused = callbacks.allocate(callbacks.user_data, 2 * kGiB + (64 << 20),
                                              CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES, nullptr, &out);
      assert(refused == CUGEO_GEOMETRY_CUDA_CAPACITY && out == nullptr);
      assert(cugeo::geometry::cudf::detail::map_spatial_status(refused) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
      assert(callbacks.allocate(callbacks.user_data, 64 << 20, CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES,
                                nullptr, &out) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
             out != nullptr);
      callbacks.deallocate(callbacks.user_data, out, 64 << 20, CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES,
                           nullptr);
    }
    CUcontext popped{};
    assert(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == primary);
    assert(cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS);
  }
  cugeo_geometry_cudf_context_release(context);
  assert(context_limit(kGiB, &context) == kGiB);
  cugeo_geometry_cudf_context_release(context);
  assert(context_limit(4 * kGiB, &context) == 2 * kGiB);
  cugeo_geometry_cudf_context_release(context);
  assert(unsetenv(kIntegrated) == 0);
  auto const unset = context_limit(0, &context);
  cugeo_geometry_cudf_context_release(context);
  assert(unset == (integrated != 0 ? 2 * kGiB : 0));
  assert(unsetenv(kCap) == 0);
  std::printf("integrated %d: bound 2 GiB over a reserve of %llu bytes\n", integrated,
              static_cast<unsigned long long>(reserve));
  return true;
}

}

// A process pool whose usage reading can trim it right after the reading
// is taken: the trimmed bytes leave its reserved figure and join the
// device's free figure, which the cap (CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES) sets.
struct TrimmingPool {
  std::uint64_t reserved{};
  std::uint64_t used{};
  std::uint64_t free{};
  std::uint64_t trim{};
  // The usage reading (1-based) the trim follows; every one with trim_every.
  int trim_after{};
  bool trim_every{};
  int readings{};
  // The free figure after each second reading's trim, in order: memory
  // outside the pool's accounting taken or returned between samples.
  std::vector<std::uint64_t> free_after_pairs{};
} trimming;

void set_free_figure(std::uint64_t bytes) {
  assert(setenv(kCap, std::to_string(bytes).c_str(), 1) == 0);
}

// Moves up to `bytes` of the pool's free blocks to the device's free figure.
void trim_free_blocks(std::uint64_t bytes) {
  bytes = std::min(bytes, trimming.reserved - trimming.used);
  trimming.reserved -= bytes;
  trimming.free += bytes;
  set_free_figure(trimming.free);
}

CUresult trimming_usage(CUmemoryPool, std::uint64_t* reserved, std::uint64_t* used) {
  *reserved = trimming.reserved;
  *used = trimming.used;
  ++trimming.readings;
  if (trimming.trim_every || trimming.readings == trimming.trim_after) {
    trim_free_blocks(trimming.trim);
  }
  auto const pair = static_cast<std::size_t>(trimming.readings / 2);
  if (trimming.readings % 2 == 0 && pair <= trimming.free_after_pairs.size()) {
    trimming.free = trimming.free_after_pairs[pair - 1];
    set_free_figure(trimming.free);
  }
  return CUDA_SUCCESS;
}

CUresult no_create(CUmemoryPool*, int) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult no_trim(CUmemoryPool, std::size_t) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult no_grow(CUmemoryPool, CUstream, std::size_t, bool* allocated) {
  *allocated = false;
  return CUDA_ERROR_NOT_SUPPORTED;
}

cugeo::geometry::cudf::detail::DevicePoolOps const kTrimmingPoolOps{no_create, no_trim, trimming_usage,
                                                           no_grow};

// A trim that lands inside a fresh room sample is counted once: the room is
// the free figure plus the pool's reserve as they stand together, before or
// after the trim, never the free figure after it plus the reserve before it;
// the sample that saw the trim is not cached, so a later cached reading is
// exact too, and so is one after a trim that lands between the sample and
// it. Readings that never settle give the smallest room and cache nothing.
// The device's own free figure must exceed every cap set here.
void a_trim_across_the_room_sample_is_counted_once() {
  using cugeo::geometry::cudf::detail::DeviceMemoryLimit;
  using cugeo::geometry::cudf::detail::device_free_queries;
  using cugeo::geometry::cudf::detail::invalidate_device_free_samples;
  CUdevice device{};
  CUcontext primary{};
  assert(cuDeviceGet(&device, 0) == CUDA_SUCCESS);
  assert(cuDevicePrimaryCtxRetain(&primary, device) == CUDA_SUCCESS);
  assert(cuCtxPushCurrent(primary) == CUDA_SUCCESS);
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
  cugeo::geometry::cudf::detail::DevicePool const pool{reinterpret_cast<CUmemoryPool>(std::uintptr_t{0x3000}),
                                              kTrimmingPoolOps};
  DeviceMemoryLimit limit{pool, 0};
  limit.state()->sample_lifetime = std::chrono::hours{1};
  auto const reset = [](int trim_after) {
    trimming = {1024 * kMiB, 256 * kMiB, 512 * kMiB, 256 * kMiB, trim_after, false, 0, {}};
    set_free_figure(trimming.free);
    invalidate_device_free_samples();
  };
  // The free figure plus the reserve as they stand now.
  auto const truth = [] { return trimming.free + trimming.reserved - trimming.used; };

  reset(0);
  assert(cugeo::geometry::cudf::detail::device_free_bytes() == 512 * kMiB);
  assert(limit.available_bytes() == 1280 * kMiB);
  auto const untrimmed_readings = trimming.readings;

  // The trim follows the sample's first pool reading, before the free one.
  reset(1);
  auto queries = device_free_queries();
  auto const crossed = limit.available_bytes();
  std::printf("room across a trim: %llu, %llu as it stands\n",
              static_cast<unsigned long long>(crossed), static_cast<unsigned long long>(truth()));
  std::fflush(stdout);
  assert(crossed == truth() && crossed == 1280 * kMiB);
  // The pool is read on both sides of each free reading; the first sample
  // saw the trim, the second settled.
  assert(untrimmed_readings == 2);
  assert(trimming.readings == 4 && device_free_queries() == queries + 2);
  // The settled sample is the one cached: a later reading queries nothing
  // and stays exact.
  queries = device_free_queries();
  assert(limit.available_bytes() == truth() && device_free_queries() == queries);

  // A trim between the cached sample and a later reading leaves it exact.
  trim_free_blocks(128 * kMiB);
  assert(limit.available_bytes() == truth() && device_free_queries() == queries);

  // Readings that never settle, each trimming 32 MiB, while the free figure
  // moves between samples: the four samples read rooms of 1280, 1216, 1088
  // and 1152 MiB, and the room is the smallest, from the third. Nothing is
  // cached, so the next reading samples again.
  reset(0);
  trimming.trim = 32 * kMiB;
  trimming.trim_every = true;
  trimming.free_after_pairs = {512 * kMiB, 448 * kMiB, 576 * kMiB};
  queries = device_free_queries();
  auto const unsettled = limit.available_bytes();
  std::printf("unsettled room: %llu, smallest sample %llu\n",
              static_cast<unsigned long long>(unsettled),
              static_cast<unsigned long long>(1088 * kMiB));
  std::fflush(stdout);
  assert(unsettled == 1088 * kMiB);
  assert(trimming.readings == 8 && device_free_queries() == queries + 4);
  assert(unsettled <= truth());
  static_cast<void>(limit.available_bytes());
  assert(device_free_queries() > queries + 4);

  assert(unsetenv(kCap) == 0);
  invalidate_device_free_samples();
  CUcontext popped{};
  assert(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == primary);
  assert(cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS);
  std::puts("device free memory: a trim across the room sample is counted once");
}

int main() {
  reads_the_allocatable_figure();
  reports_the_sdk_failure();
  classifies_a_failed_reading();
  reads_device_zero();
  the_cap_only_lowers_the_reading();
  a_malformed_cap_is_refused();
  a_context_refuses_a_malformed_cap();
  bounds_an_integrated_device();
  the_integrated_hook_is_one_or_unset();
  a_trim_across_the_room_sample_is_counted_once();
  // Last, so a skip reports every other check as run.
  return bounds_a_context_on_device_zero() ? 0 : 77;
}
