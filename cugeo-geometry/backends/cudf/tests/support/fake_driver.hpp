// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "device_memory_pool.hpp"
#include "native_context_state.hpp"
#include "native_ops.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::test::fake {

// The handles the fake hands out; device 0 is CUdevice kDevice.
inline constexpr std::uintptr_t kPrimary = 0x100;
inline constexpr std::uintptr_t kStream = 0x200;
inline constexpr std::uintptr_t kSpatial = 0x400;
inline constexpr std::uintptr_t kPool = 0x500;
inline constexpr CUdeviceptr kValidation = 0x600;
inline constexpr std::uintptr_t kFirstEvent = 0x800;
inline constexpr CUdevice kDevice = 7;

// Cleanup call codes in `cleanup_calls`, and the code `cleanup_fail` fails.
enum Cleanup : int {
  kPushCleanup = 1,
  kEventRecordCleanup = 2,
  kStreamSyncCleanup = 3,
  kEventDestroyCleanup = 4,
  kStreamDestroyCleanup = 5,
  kPopCleanup = 6,
  kPrimaryReleaseCleanup = 7,
  kMemFreeCleanup = 8,
};

struct Driver {
  // The fallible call that fails (1-based count of fallible calls); 0 fails
  // none.
  int fail_at{};
  int call{};
  // Live objects.
  int primaries{};
  int streams{};
  int events{};
  int spatials{};
  int validation_blocks{};
  int pools{};
  int trims{};
  int grows{};
  // The pool's reserved bytes; trimming sets it to the bytes kept, never
  // below used, and a growth to at least used plus the bytes it allocated.
  std::uint64_t reserve{};
  // The pool's bytes that live allocations use, inside reserve.
  std::uint64_t used{};
  // When set, the usage reading numbered usage_failure_at (1 the first after
  // the driver was made) fails with it.
  CUresult usage_failure{CUDA_SUCCESS};
  int usage_failure_at{};
  int usages{};
  // When set, a growth's allocation fails with it after growing the pool by
  // grow_partial bytes.
  CUresult grow_refusal{CUDA_SUCCESS};
  std::uint64_t grow_partial{};
  // When set, a growth's allocation succeeds and its release fails with it.
  CUresult grow_release_failure{CUDA_SUCCESS};
  // When set, a trim fails with it and keeps the reserve.
  CUresult trim_failure{CUDA_SUCCESS};
  // Pool bytes the spatial child frees when it is released, drained back
  // into the reserve.
  std::uint64_t child_frees{};
  // When nonzero, the device bytes a spatial child must be created with.
  std::uint64_t spatial_owned_bytes{};
  bool reject_push{};
  // While set, push, pop, event record and primary release are recorded in
  // cleanup_calls; stream sync, event and stream destroy and memory free
  // always are.
  bool retiring{};
  int cleanup_fail{};
  std::vector<int> cleanup_calls;
  std::vector<CUcontext> stack;
};

inline Driver driver;

inline bool fail() { return driver.fail_at != 0 && ++driver.call == driver.fail_at; }
inline CUcontext primary() { return reinterpret_cast<CUcontext>(kPrimary); }
inline CUstream stream() { return reinterpret_cast<CUstream>(kStream); }
inline CUmemoryPool pool() { return reinterpret_cast<CUmemoryPool>(kPool); }
inline CUresult cleanup(Cleanup code) {
  driver.cleanup_calls.push_back(code);
  return driver.cleanup_fail == code ? CUDA_ERROR_UNKNOWN : CUDA_SUCCESS;
}

inline CUresult init(unsigned int flags) {
  assert(flags == 0);
  return fail() ? CUDA_ERROR_UNKNOWN : CUDA_SUCCESS;
}
inline CUresult device_count(int* count) {
  if (fail()) return CUDA_ERROR_UNKNOWN;
  *count = 1;
  return CUDA_SUCCESS;
}
inline CUresult device_get(CUdevice* device, int ordinal) {
  assert(ordinal == 0);
  if (fail()) return CUDA_ERROR_UNKNOWN;
  *device = kDevice;
  return CUDA_SUCCESS;
}
inline CUresult primary_retain(CUcontext* value, CUdevice device) {
  assert(device == kDevice);
  if (fail()) return CUDA_ERROR_UNKNOWN;
  *value = primary();
  ++driver.primaries;
  return CUDA_SUCCESS;
}
inline CUresult primary_release(CUdevice device) {
  assert(device == kDevice);
  auto const result = driver.retiring ? cleanup(kPrimaryReleaseCleanup) : CUDA_SUCCESS;
  if (driver.primaries != 0) --driver.primaries;
  return result;
}
inline CUresult push(CUcontext value) {
  if (driver.retiring && cleanup(kPushCleanup) != CUDA_SUCCESS) return CUDA_ERROR_UNKNOWN;
  if (driver.reject_push) return CUDA_ERROR_INVALID_CONTEXT;
  if (fail()) return CUDA_ERROR_UNKNOWN;
  driver.stack.push_back(value);
  return CUDA_SUCCESS;
}
inline CUresult pop(CUcontext* value) {
  if (driver.retiring && cleanup(kPopCleanup) != CUDA_SUCCESS) return CUDA_ERROR_UNKNOWN;
  if (fail()) return CUDA_ERROR_UNKNOWN;
  if (driver.stack.empty()) return CUDA_ERROR_INVALID_CONTEXT;
  *value = driver.stack.back();
  driver.stack.pop_back();
  return CUDA_SUCCESS;
}
inline CUresult stream_create(CUstream* value, unsigned int flags) {
  assert(flags == CU_STREAM_NON_BLOCKING);
  if (fail()) return CUDA_ERROR_UNKNOWN;
  *value = stream();
  ++driver.streams;
  return CUDA_SUCCESS;
}
inline CUresult stream_sync(CUstream value) {
  assert(value == stream());
  return cleanup(kStreamSyncCleanup);
}
inline CUresult stream_destroy(CUstream value) {
  assert(value == stream());
  --driver.streams;
  return cleanup(kStreamDestroyCleanup);
}
inline CUresult event_create(CUevent* value, unsigned int flags) {
  assert(flags == CU_EVENT_DISABLE_TIMING);
  if (fail()) return CUDA_ERROR_UNKNOWN;
  *value = reinterpret_cast<CUevent>(kFirstEvent + static_cast<std::uintptr_t>(driver.events));
  ++driver.events;
  return CUDA_SUCCESS;
}
inline CUresult event_record(CUevent value, CUstream on) {
  assert(value != nullptr && on != nullptr);
  if (driver.retiring) return cleanup(kEventRecordCleanup);
  return fail() ? CUDA_ERROR_UNKNOWN : CUDA_SUCCESS;
}
inline CUresult event_destroy(CUevent value) {
  assert(value != nullptr);
  --driver.events;
  return cleanup(kEventDestroyCleanup);
}
inline CUresult mem_alloc(CUdeviceptr* value, std::size_t bytes) {
  assert(bytes == cugeo::geometry::cudf::detail::kNativeValidationStatusBytes);
  if (fail()) return CUDA_ERROR_OUT_OF_MEMORY;
  *value = kValidation;
  ++driver.validation_blocks;
  return CUDA_SUCCESS;
}
inline CUresult mem_free(CUdeviceptr value) {
  assert(value == kValidation);
  assert(!driver.stack.empty() && driver.stack.back() == primary());
  --driver.validation_blocks;
  return cleanup(kMemFreeCleanup);
}
inline cugeo_geometry_cuda_status spatial_create(char const* expected, cugeo_geometry_cuda_context_options const* options, cugeo_geometry_cuda_context** value,
                                   cugeo_geometry_cuda_diagnostic*) {
  *value = nullptr;
  if (expected == nullptr || std::strcmp(expected, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) != 0)
    return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
  assert(options->device_ordinal == 0);
  assert(driver.spatial_owned_bytes == 0 ||
         options->owned_device_bytes == driver.spatial_owned_bytes);
  if (fail()) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  *value = reinterpret_cast<cugeo_geometry_cuda_context*>(kSpatial);
  ++driver.spatials;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
inline void spatial_release(cugeo_geometry_cuda_context* value) {
  assert(value == reinterpret_cast<cugeo_geometry_cuda_context*>(kSpatial));
  --driver.spatials;
  driver.reserve += std::exchange(driver.child_frees, 0);
}
inline cugeo_geometry_cuda_status spatial_identity(cugeo_geometry_cuda_context*, CUcontext* context, std::int32_t* device,
                                     cugeo_geometry_cuda_diagnostic*) {
  if (fail()) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  *context = primary();
  *device = 0;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
// The device's pool is the process's: made once, never destroyed. A context
// returns its reserve when it retires under its primary context.
inline CUresult pool_create(CUmemoryPool* value, int ordinal) {
  assert(ordinal == 0);
  ++driver.pools;
  *value = pool();
  return CUDA_SUCCESS;
}
inline CUresult pool_trim(CUmemoryPool value, std::size_t keep) {
  assert(value == pool());
  assert(!driver.stack.empty() && driver.stack.back() == primary());
  ++driver.trims;
  if (driver.trim_failure != CUDA_SUCCESS) return driver.trim_failure;
  if (keep < driver.reserve) driver.reserve = std::max<std::uint64_t>(keep, driver.used);
  return CUDA_SUCCESS;
}
inline CUresult pool_usage(CUmemoryPool value, std::uint64_t* reserved, std::uint64_t* used) {
  assert(value == pool());
  if (++driver.usages == driver.usage_failure_at && driver.usage_failure != CUDA_SUCCESS) {
    return driver.usage_failure;
  }
  *reserved = driver.reserve;
  *used = driver.used;
  return CUDA_SUCCESS;
}

inline CUresult pool_grow(CUmemoryPool value, CUstream on, std::size_t bytes, bool* allocated) {
  assert(value == pool() && on == stream());
  assert(!driver.stack.empty() && driver.stack.back() == primary());
  ++driver.grows;
  *allocated = false;
  if (driver.grow_refusal != CUDA_SUCCESS) {
    driver.reserve += driver.grow_partial;
    return driver.grow_refusal;
  }
  *allocated = true;
  if (driver.reserve < driver.used + bytes) driver.reserve = driver.used + bytes;
  return driver.grow_release_failure;
}

inline cugeo::geometry::cudf::detail::DevicePoolOps const pool_ops{pool_create, pool_trim, pool_usage,
                                                          pool_grow};
// A discrete device: every other attribute is 0 as well.
inline CUresult device_attribute(int* value, CUdevice_attribute, CUdevice device) {
  assert(device == kDevice);
  *value = 0;
  return CUDA_SUCCESS;
}

inline cugeo::geometry::cudf::detail::NativeOps const ops{
    init,           device_count,  device_get,     primary_retain, primary_release,
    push,           pop,           stream_create,  stream_sync,    stream_destroy,
    event_create,   event_record,  event_destroy,  mem_alloc,      mem_free,
    spatial_create, spatial_release, spatial_identity, &pool_ops,   device_attribute};

}
