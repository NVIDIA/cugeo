// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A context's device reclaimer (cugeo_geometry_cudf_context_desc.device_reclaimer) as its
// device memory limit calls it.
#include "api_boundary.hpp"
#include "device_allocator_resource.hpp"
#include "device_memory_limit.hpp"

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace {

int checks = 0;

void expect(bool condition, std::string const& message) {
  if (!condition) {
    std::fprintf(stderr, "device_reclaim_test: %s\n", message.c_str());
    std::exit(1);
  }
  ++checks;
}

using cugeo::geometry::cudf::detail::DeviceAllocatorResource;
using cugeo::geometry::cudf::detail::DeviceMemoryLimit;
using cugeo::geometry::cudf::detail::LimitedDeviceResource;
using cugeo::geometry::cudf::detail::StatusError;

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
constexpr std::uint64_t kLimit = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES;
constexpr std::size_t kAlignment = 256;

// An application's device allocator over cudaMalloc that refuses whatever
// would lend more than `cap` bytes at once (0: no cap).
struct Device final {
  std::uint64_t cap{};
  std::uint64_t lent{};
  std::uint64_t refusals{};

  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t, std::uintptr_t,
                               void** out) {
    auto& self = *static_cast<Device*>(state);
    if (self.cap != 0 && self.lent + bytes > self.cap) {
      ++self.refusals;
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    if (cudaMalloc(out, bytes) != cudaSuccess) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    self.lent += bytes;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  static void deallocate(void* state, void* pointer, std::uint64_t bytes, std::uint64_t,
                         std::uintptr_t) {
    static_cast<void>(cudaFree(pointer));
    static_cast<Device*>(state)->lent -= bytes;
  }
  [[nodiscard]] cugeo_geometry_cudf_allocator callbacks() {
    auto allocator = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    allocator.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
    allocator.user_data = this;
    allocator.allocate = allocate;
    allocator.deallocate = deallocate;
    return allocator;
  }
};

// An application's retained blocks, allocated through the limit's resource,
// which reclaim frees one at a time until it has released `bytes`.
struct Retained final {
  LimitedDeviceResource* resource{};
  std::vector<void*> blocks;
  std::uint64_t block_bytes{};
  std::uint64_t calls{};
  std::uint64_t releases{};
  // Called inside reclaim, before it frees anything.
  std::function<void()> inside;

  static std::uint64_t reclaim(void* state, std::uint64_t bytes) {
    auto& self = *static_cast<Retained*>(state);
    ++self.calls;
    if (self.inside) self.inside();
    std::uint64_t released = 0;
    while (released < bytes && !self.blocks.empty()) {
      self.resource->deallocate_sync(self.blocks.back(), self.block_bytes, kAlignment);
      self.blocks.pop_back();
      released += self.block_bytes;
    }
    return released;
  }
  static std::uint64_t reclaimable(void* state) {
    auto const& self = *static_cast<Retained*>(state);
    return self.blocks.size() * self.block_bytes;
  }
  static void release(void* state) { ++static_cast<Retained*>(state)->releases; }

  [[nodiscard]] cugeo_geometry_cudf_device_reclaimer callbacks() {
    auto reclaimer = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_reclaimer);
    reclaimer.user_data = this;
    reclaimer.reclaim = reclaim;
    reclaimer.reclaimable = reclaimable;
    reclaimer.release = release;
    return reclaimer;
  }
  void hold(std::size_t count, std::uint64_t bytes) {
    block_bytes = bytes;
    for (std::size_t i = 0; i < count; ++i) {
      blocks.push_back(resource->allocate_sync(bytes, kAlignment));
    }
  }
};

bool refused(LimitedDeviceResource& resource, std::uint64_t bytes) {
  try {
    resource.deallocate_sync(resource.allocate_sync(bytes, kAlignment), bytes, kAlignment);
    return false;
  } catch (rmm::out_of_memory const&) {
    return true;
  }
}

// Under the limit: 768 MiB retained leaves 256 MiB; a 512 MiB allocation
// fits once two of the retained 128 MiB blocks are released.
void under_the_limit() {
  Device device;
  DeviceAllocatorResource upstream{device.callbacks()};
  Retained retained;
  {
    DeviceMemoryLimit limit{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, kLimit};
    auto resource = limit.resource();
    retained.resource = &resource;
    limit.reclaim_through(retained.callbacks());
    retained.hold(6, 128 * kMiB);
    expect(refused(resource, 512 * kMiB) && retained.calls == 0,
           "an unarmed reclaimer was called or the allocation fit");
    auto const before = limit.available_bytes();
    limit.arm_reclaimer();
    expect(limit.available_bytes() == before + 6 * 128 * kMiB,
           "available bytes do not count the reclaimable bytes");

    auto* block = resource.allocate_sync(512 * kMiB, kAlignment);
    expect(retained.calls == 1 && retained.blocks.size() == 2,
           "the refused allocation was not retried after one reclaim of its bytes");
    expect(limit.used_bytes() == 2 * 128 * kMiB + 512 * kMiB, "the retried allocation's charge");

    expect(refused(resource, 1024 * kMiB), "an allocation past the whole limit fit");
    expect(retained.blocks.empty() && retained.calls == 3,
           "the refusal did not reclaim everything kept, then once more for nothing");
    auto const calls = retained.calls;
    expect(refused(resource, 1024 * kMiB) && retained.calls == calls + 1,
           "an allocation was not refused once reclaim released nothing");
    resource.deallocate_sync(block, 512 * kMiB, kAlignment);
    expect(limit.used_bytes() == 0, "the limit's charges after every free");
    expect(retained.releases == 0, "released while the limit lives");
  }
  expect(retained.releases == 1, "an armed reclaimer was not released once");
}

// Without a limit, the upstream's own refusal is reclaimed for; an
// allocation the reclaimer makes is refused without calling it again.
void upstream_exhaustion() {
  Device device;
  device.cap = 512 * kMiB;
  DeviceAllocatorResource upstream{device.callbacks()};
  Retained retained;
  {
    DeviceMemoryLimit limit{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, 0};
    auto resource = limit.resource();
    retained.resource = &resource;
    limit.reclaim_through(retained.callbacks());
    limit.arm_reclaimer();
    retained.hold(3, 128 * kMiB);
    retained.inside = [&] {
      expect(refused(resource, 1024 * kMiB) && retained.calls == 1,
             "an allocation inside reclaim fit or called reclaim again");
    };
    auto* block = resource.allocate_sync(256 * kMiB, kAlignment);
    expect(retained.calls == 1 && retained.blocks.size() == 1 && device.refusals >= 2,
           "the upstream's refusal was not reclaimed for once");
    retained.inside = nullptr;
    resource.deallocate_sync(block, 256 * kMiB, kAlignment);
    for (auto* held : retained.blocks) resource.deallocate_sync(held, 128 * kMiB, kAlignment);
    retained.blocks.clear();
  }
  expect(retained.releases == 1, "an armed reclaimer was not released once");
}

void never_armed() {
  Device device;
  DeviceAllocatorResource upstream{device.callbacks()};
  Retained retained;
  {
    DeviceMemoryLimit limit{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, kLimit};
    limit.reclaim_through(retained.callbacks());
  }
  expect(retained.releases == 0, "a reclaimer released though never armed");
}

void descriptor_checks() {
  Device device;
  DeviceAllocatorResource upstream{device.callbacks()};
  DeviceMemoryLimit limit{::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, 0};
  Retained retained;
  auto const status = [&](cugeo_geometry_cudf_device_reclaimer const& reclaimer) -> cugeo_geometry_cudf_status {
    try {
      limit.reclaim_through(reclaimer);
      return CUGEO_GEOMETRY_CUDF_SUCCESS;
    } catch (StatusError const& error) {
      return error.status();
    }
  };
  auto reclaimer = retained.callbacks();
  reclaimer.struct_size -= 8;
  expect(status(reclaimer) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "struct size");
  reclaimer = retained.callbacks();
  reclaimer.struct_size += 1;
  expect(status(reclaimer) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "descriptor size");
  reclaimer = retained.callbacks();
  reclaimer.reserved[3] = 1;
  expect(status(reclaimer) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "reserved field");
  reclaimer = retained.callbacks();
  reclaimer.reclaim = nullptr;
  expect(status(reclaimer) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "missing reclaim");
  reclaimer = retained.callbacks();
  reclaimer.reclaimable = nullptr;
  reclaimer.release = nullptr;
  expect(status(reclaimer) == CUGEO_GEOMETRY_CUDF_SUCCESS, "optional callbacks");
}

}

int main() {
  under_the_limit();
  upstream_exhaustion();
  never_armed();
  descriptor_checks();
  std::printf("device_reclaim_test: %d checks passed\n", checks);
  return 0;
}
