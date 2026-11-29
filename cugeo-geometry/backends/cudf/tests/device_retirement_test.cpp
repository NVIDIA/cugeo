// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Synchronous deallocation of an application's device allocator's blocks
// when the wait that shows their work complete fails (cudaDeviceSynchronize
// and cuCtxSynchronize are interposed here to fail on demand).
#include "device_allocator_resource.hpp"
#include "device_memory_limit.hpp"

#include <rmm/aligned.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

namespace {

int checks = 0;

void expect(bool condition, std::string const& message) {
  if (!condition) {
    std::fprintf(stderr, "device_retirement_test: %s\n", message.c_str());
    std::exit(1);
  }
  ++checks;
}

std::atomic<bool> fail_waits{false};
std::atomic<std::uint64_t> failed_waits{0};

using cugeo::geometry::cuda::test_support::next_symbol;

}

extern "C" cudaError_t cudaDeviceSynchronize() {
  static auto const real = next_symbol<cudaError_t (*)()>("cudaDeviceSynchronize");
  auto const status = real();
  if (status == cudaSuccess && fail_waits.load()) {
    ++failed_waits;
    return cudaErrorLaunchFailure;
  }
  return status;
}

extern "C" CUresult cuCtxSynchronize() {
  static auto const real = next_symbol<CUresult (*)()>("cuCtxSynchronize");
  auto const status = real();
  if (status == CUDA_SUCCESS && fail_waits.load()) {
    ++failed_waits;
    return CUDA_ERROR_LAUNCH_FAILED;
  }
  return status;
}

namespace {

using cugeo::geometry::cudf::detail::DeviceAllocatorResource;
using cugeo::geometry::cudf::detail::DeviceMemoryLimit;

// An application's device allocator over cudaMallocAsync, tracked.
struct Device final {
  std::mutex mutex;
  std::map<void*, std::uint64_t> blocks;
  std::atomic<std::uint64_t> returned{0};
  std::atomic<int> releases{0};

  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t,
                               std::uintptr_t stream, void** out) {
    auto& self = *static_cast<Device*>(state);
    void* block = nullptr;
    if (cudaMallocAsync(&block, bytes == 0 ? 1 : bytes, reinterpret_cast<cudaStream_t>(stream)) !=
        cudaSuccess)
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    std::lock_guard lock{self.mutex};
    self.blocks.emplace(block, bytes);
    *out = block;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  static void deallocate(void* state, void* pointer, std::uint64_t bytes, std::uint64_t,
                         std::uintptr_t stream) {
    auto& self = *static_cast<Device*>(state);
    {
      std::lock_guard lock{self.mutex};
      auto const found = self.blocks.find(pointer);
      expect(found != self.blocks.end() && found->second == bytes, "foreign device block");
      self.blocks.erase(found);
    }
    ++self.returned;
    expect(cudaFreeAsync(pointer, reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
           "device block free");
  }
  static void release(void* state) { ++static_cast<Device*>(state)->releases; }

  cugeo_geometry_cudf_allocator callbacks() {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
    value.user_data = this;
    value.allocate = allocate;
    value.deallocate = deallocate;
    value.release = release;
    return value;
  }
};

constexpr std::size_t kBytes = 4096;
constexpr std::size_t kAlignment = rmm::CUDA_ALLOCATION_ALIGNMENT;

void resource_sync() {
  {
    Device device;
    auto const callbacks = device.callbacks();
    {
      DeviceAllocatorResource resource{callbacks};
      resource.arm_release();
      auto* block = resource.allocate_sync(kBytes, kAlignment);
      resource.deallocate_sync(block, kBytes, kAlignment);
      expect(device.returned.load() == 1 && device.blocks.empty(), "a retired block not returned");
    }
    expect(device.releases.load() == 1, "baseline release");
  }
  auto* device = new Device{};  // Kept: its block is never returned.
  auto const callbacks = device->callbacks();
  {
    DeviceAllocatorResource resource{callbacks};
    resource.arm_release();
    auto* block = resource.allocate_sync(kBytes, kAlignment);
    fail_waits = true;
    resource.deallocate_sync(block, kBytes, kAlignment);
    fail_waits = false;
    expect(failed_waits.load() != 0, "no device synchronization failed");
    expect(device->returned.load() == 0 && device->blocks.size() == 1,
           "a block returned after the device synchronization failed");
  }
  expect(device->releases.load() == 0, "release called with a block kept");
}

void limit_sync() {
  CUcontext primary{};
  expect(cuDevicePrimaryCtxRetain(&primary, 0) == CUDA_SUCCESS, "primary context");
  CUstream stream{};
  expect(cuCtxPushCurrent(primary) == CUDA_SUCCESS &&
             cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
         "sync stream");
  {
    Device device;
    auto const callbacks = device.callbacks();
    {
      DeviceAllocatorResource upstream{callbacks};
      upstream.arm_release();
      DeviceMemoryLimit limit{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, 0};
      limit.bind_sync_stream(primary, stream);
      auto resource = limit.resource();
      auto* block = resource.allocate_sync(kBytes, kAlignment);
      resource.deallocate_sync(block, kBytes, kAlignment);
      expect(device.returned.load() == 1 && limit.used_bytes() == 0,
             "a retired limit block not returned");
    }
    expect(device.releases.load() == 1, "baseline limit release");
  }
  auto* device = new Device{};  // Kept: its block is never returned.
  auto const callbacks = device->callbacks();
  {
    DeviceAllocatorResource upstream{callbacks};
    upstream.arm_release();
    DeviceMemoryLimit limit{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, 0};
    limit.bind_sync_stream(primary, stream);
    auto resource = limit.resource();
    auto* block = resource.allocate_sync(kBytes, kAlignment);
    auto const waits = failed_waits.load();
    fail_waits = true;
    resource.deallocate_sync(block, kBytes, kAlignment);
    fail_waits = false;
    expect(failed_waits.load() > waits, "no context synchronization failed");
    expect(device->returned.load() == 0 && device->blocks.size() == 1,
           "a limit block returned after the context synchronization failed");
    expect(limit.used_bytes() != 0 &&
               limit.owned_allocation(reinterpret_cast<std::uintptr_t>(block), kBytes).has_value(),
           "a kept limit block uncharged or forgotten");
  }
  expect(device->releases.load() == 0, "limit release called with a block kept");
  expect(cuStreamDestroy(stream) == CUDA_SUCCESS, "sync stream destroy");
  CUcontext popped{};
  static_cast<void>(cuCtxPopCurrent(&popped));
}

}

int main() {
  expect(cudaFree(nullptr) == cudaSuccess, "CUDA context");
  resource_sync();
  limit_sync();
  std::printf("device_retirement_test: %d checks, %llu failed waits\n", checks,
              static_cast<unsigned long long>(failed_waits.load()));
  return 0;
}
