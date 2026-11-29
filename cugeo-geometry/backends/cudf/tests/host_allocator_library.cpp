// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"

#include <cuda/memory_pool>

#include <cuda.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace {

std::uint64_t granules(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }

struct Host final {
  // CCCL's default properties leave the release threshold unbounded.
  explicit Host(int device) : pool{::cuda::device_ref{device}} {}

  void note() {
    auto const reserved = pool.attribute(::cuda::memory_pool_attributes::reserved_mem_current);
    auto const used = pool.attribute(::cuda::memory_pool_attributes::used_mem_current);
    auto seen = peak_reserved.load();
    while (reserved > seen && !peak_reserved.compare_exchange_weak(seen, reserved)) {}
    seen = peak_used.load();
    while (used > seen && !peak_used.compare_exchange_weak(seen, used)) {}
  }

  ::cuda::device_memory_pool pool;
  std::mutex mutex;
  std::unordered_map<void*, std::uint64_t> sizes;
  std::atomic<std::uint64_t> live{0}, peak{0}, allocations{0}, refusals{0};
  std::atomic<std::uint64_t> peak_reserved{0}, peak_used{0};
  std::atomic<int> releases{0};
};

Host* host = nullptr;
cugeo_geometry_cudf_allocator callbacks{};

cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t alignment,
                      std::uintptr_t stream, void** out) {
  auto& self = *static_cast<Host*>(state);
  void* pointer = nullptr;
  try {
    pointer = self.pool.allocate(::cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream)},
                                 bytes == 0 ? 1 : bytes, alignment);
  } catch (...) {
    ++self.refusals;
    return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  }
  {
    std::lock_guard lock{self.mutex};
    self.sizes.emplace(pointer, bytes);
  }
  auto const now = self.live.fetch_add(granules(bytes)) + granules(bytes);
  auto seen = self.peak.load();
  while (now > seen && !self.peak.compare_exchange_weak(seen, now)) {}
  ++self.allocations;
  self.note();
  *out = pointer;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

void deallocate(void* state, void* pointer, std::uint64_t bytes, std::uint64_t alignment,
                std::uintptr_t stream) {
  auto& self = *static_cast<Host*>(state);
  {
    std::lock_guard lock{self.mutex};
    auto const found = self.sizes.find(pointer);
    if (found == self.sizes.end() || found->second != bytes) {
      std::fprintf(stderr, "host allocator: foreign deallocation\n");
      std::abort();
    }
    self.sizes.erase(found);
  }
  self.pool.deallocate(::cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream)}, pointer,
                       bytes == 0 ? 1 : bytes, alignment);
  self.live -= granules(bytes);
}

void release(void* state) { ++static_cast<Host*>(state)->releases; }

__attribute__((destructor)) void report() {
  if (host == nullptr) return;
  std::fprintf(stderr,
               "{\"host_allocator\":1,\"allocations\":%llu,\"refusals\":%llu,"
               "\"peak_held_bytes\":%llu,\"pool_peak_reserved_bytes\":%llu,"
               "\"pool_peak_used_bytes\":%llu,\"held_at_exit_bytes\":%llu,\"releases\":%d}\n",
               static_cast<unsigned long long>(host->allocations.load()),
               static_cast<unsigned long long>(host->refusals.load()),
               static_cast<unsigned long long>(host->peak.load()),
               static_cast<unsigned long long>(host->peak_reserved.load()),
               static_cast<unsigned long long>(host->peak_used.load()),
               static_cast<unsigned long long>(host->live.load()), host->releases.load());
}

}

// The process's allocator on `device`; 0 on success.
extern "C" __attribute__((visibility("default"))) int cugeo_geometry_cudf_test_host_allocator(
    std::int32_t device, cugeo_geometry_cudf_allocator const** allocator) {
  if (allocator == nullptr) return 1;
  try {
    if (host == nullptr) {
      host = new Host(device);
      callbacks = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
      callbacks.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
      callbacks.user_data = host;
      callbacks.allocate = allocate;
      callbacks.deallocate = deallocate;
      callbacks.release = release;
    }
  } catch (...) {
    return 1;
  }
  *allocator = &callbacks;
  return 0;
}
