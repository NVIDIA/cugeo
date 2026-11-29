// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A context's integrated-device bound as its device memory limit charges
// it (contracts/device-memory.md, "Integrated devices").
#include "device_allocator_resource.hpp"
#include "device_memory_limit.hpp"
#include "device_memory_pool.hpp"

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

int checks = 0;

void expect(bool condition, std::string const& message) {
  if (!condition) {
    std::fprintf(stderr, "device_reserve_lending_test: %s\n", message.c_str());
    std::exit(1);
  }
  ++checks;
}

using cugeo::geometry::cudf::detail::DeviceAllocatorResource;
using cugeo::geometry::cudf::detail::DeviceMemoryLimit;
using cugeo::geometry::cudf::detail::LimitedDeviceResource;

using AnyResource = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
constexpr std::uint64_t kBound = 64 * kMiB;
constexpr std::size_t kAlignment = 256;

// An application pool over cudaMalloc: a free block of the requested size
// is lent again (its address too) before the pool grows; available reports
// the free blocks' bytes while `reports`; with `grows` false it refuses
// what its free blocks cannot serve. `on_free` runs inside each free, after
// the block is free again.
struct Pool final {
  std::vector<std::pair<void*, std::uint64_t>> free_blocks;
  std::uint64_t held{};
  std::uint64_t grown{};
  bool reports{true};
  bool grows{true};
  std::function<void()> on_free;

  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t, std::uintptr_t,
                               void** out) {
    auto& self = *static_cast<Pool*>(state);
    for (auto block = self.free_blocks.begin(); block != self.free_blocks.end(); ++block) {
      if (block->second == bytes) {
        *out = block->first;
        self.free_blocks.erase(block);
        return CUGEO_GEOMETRY_CUDF_SUCCESS;
      }
    }
    if (!self.grows || cudaMalloc(out, bytes) != cudaSuccess) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    self.held += bytes;
    self.grown += bytes;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  static void deallocate(void* state, void* pointer, std::uint64_t bytes, std::uint64_t,
                         std::uintptr_t) {
    auto& self = *static_cast<Pool*>(state);
    self.free_blocks.emplace_back(pointer, bytes);
    if (auto hook = std::exchange(self.on_free, nullptr)) hook();
  }
  [[nodiscard]] cugeo_geometry_cudf_allocator callbacks() {
    auto allocator = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    allocator.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
    allocator.user_data = this;
    allocator.allocate = allocate;
    allocator.deallocate = deallocate;
    return allocator;
  }
  [[nodiscard]] std::uint64_t available() const {
    if (!reports) return 0;
    std::uint64_t bytes{};
    for (auto const& block : free_blocks) bytes += block.second;
    return bytes;
  }
  // Blocks the pool holds free from the start: its reserve.
  void reserve(std::size_t count, std::uint64_t bytes) {
    for (std::size_t i = 0; i < count; ++i) {
      void* pointer = nullptr;
      expect(cudaMalloc(&pointer, bytes) == cudaSuccess, "the pool's reserve");
      held += bytes;
      free_blocks.emplace_back(pointer, bytes);
    }
  }
  // Returns every free block to the device.
  void trim() {
    for (auto const& block : free_blocks) {
      static_cast<void>(cudaFree(block.first));
      held -= block.second;
    }
    free_blocks.clear();
  }
  ~Pool() { trim(); }
};

struct Bounded final {
  Pool& pool;
  DeviceAllocatorResource upstream;
  DeviceMemoryLimit limit;
  explicit Bounded(Pool& application)
      : pool(application),
        upstream(application.callbacks()),
        limit(AnyResource{upstream}, 0, [&application] { return application.available(); },
              kBound) {}
};

bool refused(LimitedDeviceResource& resource, std::uint64_t bytes) {
  try {
    resource.deallocate_sync(resource.allocate_sync(bytes, kAlignment), bytes, kAlignment);
    return false;
  } catch (rmm::out_of_memory const&) {
    return true;
  }
}

// The same through the stream-ordered allocation.
bool refused_on_stream(LimitedDeviceResource& resource, std::uint64_t bytes) {
  ::cuda::stream_ref const stream{cudaStreamPerThread};
  try {
    resource.deallocate(stream, resource.allocate(stream, bytes, kAlignment), bytes, kAlignment);
    return false;
  } catch (rmm::out_of_memory const&) {
    return true;
  }
}

// What the context's memory info reports in use (used_bytes) and the
// pool's size: an application pool's held bytes, or the process pool's
// reserved bytes.
struct Footprint final {
  std::uint64_t used{};
  std::uint64_t pool{};
  friend bool operator==(Footprint const&, Footprint const&) = default;
};

// `bytes` refused twice through `refuse`, each refusal leaving the bytes in
// use and the pool's size as they were: the second meets the same limit
// as the first.
void expect_refused_twice(DeviceMemoryLimit const& limit, std::uint64_t bytes,
                          bool (*refuse)(LimitedDeviceResource&, std::uint64_t),
                          std::function<std::uint64_t()> const& pool_size,
                          std::string const& what) {
  auto resource = limit.resource();
  auto const footprint = [&] { return Footprint{limit.used_bytes(), pool_size()}; };
  auto const before = footprint();
  expect(refuse(resource, bytes), what);
  expect(footprint() == before, what + ": the refusal left a charge or grew the pool");
  expect(refuse(resource, bytes), what + ", once more after the first refusal");
  expect(footprint() == before, what + ": the second refusal left a charge or grew the pool");
}

std::function<std::uint64_t()> held_by(Pool const& pool) {
  return [&pool] { return pool.held; };
}

std::function<std::uint64_t()> reserved_by(cugeo::geometry::cudf::detail::DevicePool const& pool) {
  return [&pool] {
    std::uint64_t reserved{};
    std::uint64_t used{};
    expect(pool.usage(reserved, used), "the process pool's usage");
    return reserved;
  };
}

// A reserve read (a free-memory reading samples it) and then returned to
// the device lends nothing: past the bound the pool would grow, so the
// allocation is refused, and the pool grew by no more than the bound.
void a_returned_reserve_lends_nothing_on_an_application_pool() {
  Pool pool;
  pool.reserve(1, 2 * kBound);
  Bounded bounded{pool};
  auto resource = bounded.limit.resource();
  static_cast<void>(bounded.limit.available_bytes());
  pool.trim();
  expect_refused_twice(bounded.limit, 3 * kBound, refused, held_by(pool),
                       "growth past the bound fit on a reserve the pool returned");
  expect(pool.grown <= kBound, "the application pool grew past the bound");
  expect(bounded.limit.used_bytes() == 0, "the refusal's charge stayed");

  pool.reserve(1, 2 * kBound);
  void* within = resource.allocate_sync(kBound, kAlignment);
  void* borrowed = resource.allocate_sync(2 * kBound, kAlignment);
  expect(bounded.limit.used_bytes() == 3 * kBound,
         "an allocation the reserve covers past the bound was refused");
  expect(pool.grown <= kBound, "the application pool grew past the bound");
  resource.deallocate_sync(borrowed, 2 * kBound, kAlignment);
  resource.deallocate_sync(within, kBound, kAlignment);
}

// The same on the process pool: its reserve, read and then released to the
// device, lends nothing.
void a_returned_reserve_lends_nothing_on_the_process_pool() {
  auto const* pool =
      cugeo::geometry::cudf::detail::device_pool(0, cugeo::geometry::cudf::detail::real_device_pool_ops());
  expect(pool != nullptr, "device 0 has no stream-ordered pool");
  {
    DeviceMemoryLimit warm{*pool, 0};
    auto resource = warm.resource();
    resource.deallocate_sync(resource.allocate_sync(4 * kBound, kAlignment), 4 * kBound,
                             kAlignment);
  }
  expect(pool->reserve_bytes() >= 4 * kBound, "the pool kept the freed block as its reserve");
  DeviceMemoryLimit bounded{*pool, 0, kBound};
  auto resource = bounded.resource();
  static_cast<void>(bounded.available_bytes());
  // The pool keeps a block whose free is still in flight on a stream.
  expect(cudaDeviceSynchronize() == cudaSuccess, "synchronize the device");
  static_cast<void>(pool->release_reserve());
  expect_refused_twice(bounded, 3 * kBound, refused, reserved_by(*pool),
                       "growth past the bound fit on a reserve the process pool released");

  void* held = resource.allocate_sync(kBound, kAlignment);
  expect(bounded.used_bytes() == kBound, "an allocation within the bound was refused");
  resource.deallocate_sync(held, kBound, kAlignment);
  static_cast<void>(pool->release_reserve());
}

// One context borrows the reserve, frees what it borrowed, and then, with
// no reserve reported, cannot grow past the bound.
void freed_lent_bytes_stop_counting_as_lent() {
  Pool pool;
  pool.reserve(2, kBound);
  Bounded bounded{pool};
  auto resource = bounded.limit.resource();
  void* within = resource.allocate_sync(kBound, kAlignment);
  void* lent = resource.allocate_sync(kBound, kAlignment);
  expect(bounded.limit.used_bytes() == 2 * kBound, "the reserve lent nothing past the bound");
  expect(pool.grown == 0, "the pool grew for bytes its reserve held");
  resource.deallocate_sync(lent, kBound, kAlignment);
  resource.deallocate_sync(within, kBound, kAlignment);
  pool.reports = false;
  expect_refused_twice(bounded.limit, 2 * kBound, refused, held_by(pool),
                       "a freed allocation's lent bytes still counted as lent");
  expect(pool.grown <= kBound, "the application pool grew past the bound");
}

// A free whose address the pool lends to another thread's allocation
// before the free returns: that allocation keeps its records. While it is
// live the limit finds it by ownership; once it is freed nothing stays
// lent, so with no reserve reported growth past the bound is refused.
void a_reused_address_keeps_its_new_allocations_records() {
  Pool pool;
  pool.reserve(2, kBound);
  Bounded bounded{pool};
  auto resource = bounded.limit.resource();
  void* within = resource.allocate_sync(kBound, kAlignment);
  void* first = resource.allocate_sync(kBound, kAlignment);
  void* second = nullptr;
  pool.on_free = [&] {
    std::thread other{[&] { second = resource.allocate_sync(kBound, kAlignment); }};
    other.join();
  };
  resource.deallocate_sync(first, kBound, kAlignment);
  expect(second == first, "the pool did not lend the freed address again");
  auto const address = reinterpret_cast<std::uintptr_t>(second);
  expect(bounded.limit.owned_allocation(address, kBound).has_value(),
         "the allocation at a reused address lost its ownership record");
  resource.deallocate_sync(second, kBound, kAlignment);
  resource.deallocate_sync(within, kBound, kAlignment);
  expect(bounded.limit.used_bytes() == 0, "the limit's charges after every free");
  pool.reports = false;
  expect_refused_twice(bounded.limit, 2 * kBound, refused, held_by(pool),
                       "a reused address's free left its lent bytes counted as lent");
}

// The same through stream-ordered calls. Their free settles the freed
// allocation's lent bytes before the pool takes the block back, so here the
// freed allocation lends nothing and the one that reuses its address borrows
// that block. While that allocation is live, what it borrowed raises the
// bound: with no reserve reported, an allocation up to the bound plus those
// bytes is admitted.
void a_reused_address_keeps_its_new_allocations_records_on_a_stream() {
  ::cuda::stream_ref const stream{cudaStreamPerThread};
  Pool pool;
  pool.reserve(1, kBound);
  Bounded bounded{pool};
  auto resource = bounded.limit.resource();
  auto const admitted = [&](std::uint64_t bytes) -> void* {
    try {
      return resource.allocate(stream, bytes, kAlignment);
    } catch (rmm::out_of_memory const&) {
      return nullptr;
    }
  };
  void* first = resource.allocate(stream, kBound, kAlignment);
  void* second = nullptr;
  pool.on_free = [&] {
    std::thread other{[&] { second = resource.allocate(stream, kBound, kAlignment); }};
    other.join();
  };
  resource.deallocate(stream, first, kBound, kAlignment);
  expect(second == first, "stream-ordered: the pool did not lend the freed address again");
  expect(bounded.limit.used_bytes() == kBound,
         "stream-ordered: the limit's charges with the reused address live");
  pool.reports = false;
  void* beside = admitted(kBound);
  expect(beside != nullptr,
         "stream-ordered: the reused address's free dropped the bytes its new allocation "
         "borrowed");
  auto const address = reinterpret_cast<std::uintptr_t>(second);
  expect(bounded.limit.owned_allocation(address, kBound).has_value(),
         "stream-ordered: the allocation at a reused address lost its ownership record");
  resource.deallocate(stream, beside, kBound, kAlignment);
  resource.deallocate(stream, second, kBound, kAlignment);
  expect(bounded.limit.used_bytes() == 0, "stream-ordered: the limit's charges after every free");
  expect_refused_twice(
      bounded.limit, 2 * kBound, refused_on_stream, held_by(pool),
      "stream-ordered: a reused address's free left its lent bytes counted as lent");
}

// An allocation the limit admits by borrowing the reserve, which the pool
// then fails (its reserve is in blocks smaller than the allocation, and it
// may not grow), returns what it borrowed: with the reserve returned to the
// device and the pool free to grow, the same request is refused, as on a
// context that never made it, and the pool does not grow.
void a_failed_upstream_allocation_returns_what_it_borrowed(
    bool (*refuse)(LimitedDeviceResource&, std::uint64_t), std::string const& path) {
  Pool pool;
  pool.reserve(2, kBound);
  pool.grows = false;
  Bounded bounded{pool};
  expect_refused_twice(bounded.limit, 2 * kBound, refuse, held_by(pool),
                       path + ": the pool served an allocation its reserve's blocks cannot");
  pool.trim();
  pool.grows = true;
  expect_refused_twice(bounded.limit, 2 * kBound, refuse, held_by(pool),
                       path + ": growth past the bound fit on bytes a failed allocation borrowed");
  expect(pool.grown == 0, path + ": the application pool grew past the bound");
}

}

int main() {
  expect(cudaSetDevice(0) == cudaSuccess, "device 0");
  a_returned_reserve_lends_nothing_on_an_application_pool();
  a_returned_reserve_lends_nothing_on_the_process_pool();
  freed_lent_bytes_stop_counting_as_lent();
  a_reused_address_keeps_its_new_allocations_records();
  a_reused_address_keeps_its_new_allocations_records_on_a_stream();
  a_failed_upstream_allocation_returns_what_it_borrowed(refused, "synchronous");
  a_failed_upstream_allocation_returns_what_it_borrowed(refused_on_stream, "stream-ordered");
  std::printf("device_reserve_lending_test: %d checks passed\n", checks);
  return 0;
}
