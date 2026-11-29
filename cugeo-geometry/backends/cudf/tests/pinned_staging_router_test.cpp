// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Pinned staging router: while a thread is bound to a context's host
// allocator, libcudf's pinned resource is a router that lends that thread's
// pinned allocations from the allocator; when the last binding ends the
// application's resource is libcudf's again.
#include "api_boundary.hpp"
#include "host_allocator_resource.hpp"
#include "pinned_host_fallback.hpp"
#include "pinned_staging_router.hpp"
#include "support/refusing_heap.hpp"

#include <cudf/detail/utilities/host_memory.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/aligned.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>
#include <cugeo_geometry_cuda_test_support/stream_gate.hpp>

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// The driver queries of the first-block check: each forwards to the driver
// unless a failure is armed for it.
enum class BlockQuery { none, memory_type, device_address };
BlockQuery failing_query = BlockQuery::none;
CUresult failing_error = CUDA_SUCCESS;
int failed_queries = 0;

extern "C" CUresult CUDAAPI cuPointerGetAttributes(unsigned int count,
                                                   CUpointer_attribute* attributes,
                                                   void** data, CUdeviceptr pointer) {
  if (failing_query == BlockQuery::memory_type) {
    ++failed_queries;
    return failing_error;
  }
  static auto* const real =
      cugeo::geometry::cuda::test_support::driver_symbol<CUresult (*)(unsigned int, CUpointer_attribute*,
                                                            void**, CUdeviceptr)>(
          "cuPointerGetAttributes");
  return real(count, attributes, data, pointer);
}

// cuda.h maps this name to cuMemHostGetDevicePointer_v2, the entry point the
// driver exports.
extern "C" CUresult CUDAAPI cuMemHostGetDevicePointer(CUdeviceptr* device, void* pointer,
                                                      unsigned int flags) {
  if (failing_query == BlockQuery::device_address) {
    ++failed_queries;
    return failing_error;
  }
  static auto* const real =
      cugeo::geometry::cuda::test_support::driver_symbol<CUresult (*)(CUdeviceptr*, void*, unsigned int)>(
          "cuMemHostGetDevicePointer_v2");
  return real(device, pointer, flags);
}

namespace {

using cugeo::geometry::cudf::detail::HostAllocator;
using cugeo::geometry::cudf::detail::HostAllocationFailed;
using cugeo::geometry::cudf::detail::HostStagingBinding;
using cugeo::geometry::cudf::detail::host_staging_release_waits;
using cugeo::geometry::cuda::test_support::StreamGate;

int checks = 0;

void expect(bool condition, char const* message) {
  if (!condition) {
    std::cerr << "pinned_staging_router_test: " << message << '\n';
    std::exit(1);
  }
  ++checks;
}

// The application's process pinned resource: real pinned memory, counted.
class CountingPinned final {
 public:
  struct State {
    rmm::mr::pinned_host_memory_resource pinned{};
    std::atomic<std::uint64_t> allocations{};
    std::atomic<std::uint64_t> deallocations{};
  };
  explicit CountingPinned(State& state) noexcept : state_{&state} {}

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    ++state_->allocations;
    return state_->pinned.allocate(stream, bytes, alignment);
  }
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept {
    ++state_->deallocations;
    state_->pinned.deallocate(stream, pointer, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    ++state_->allocations;
    return state_->pinned.allocate_sync(bytes, alignment);
  }
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
    ++state_->deallocations;
    state_->pinned.deallocate_sync(pointer, bytes, alignment);
  }
  bool operator==(CountingPinned const& other) const noexcept { return state_ == other.state_; }
  bool operator!=(CountingPinned const& other) const noexcept { return state_ != other.state_; }
  friend void get_property(CountingPinned const&, ::cuda::mr::device_accessible) noexcept {}
  friend void get_property(CountingPinned const&, ::cuda::mr::host_accessible) noexcept {}

 private:
  State* state_;
};

// How an application's host allocator makes its blocks.
enum class Memory {
  pinned,      // cudaHostAlloc, portable and mapped
  registered,  // mmap + cudaHostRegister(mapped), not portable (cuCascade on a NUMA node)
  pageable,    // malloc
};

// A context's host allocator, tracked independently.
struct Application {
  explicit Application(Memory selected = Memory::pinned) : memory(selected) {}

  Memory memory;
  std::mutex mutex;
  std::map<void*, std::uint64_t> blocks;
  std::atomic<std::uint64_t> live{0}, peak{0}, allocations{0}, deallocations{0};
  // Every allocate call, refused or not.
  std::atomic<std::uint64_t> attempts{0};
  std::atomic<int> releases{0};
  std::atomic<bool> refuse{false};
  // Refuses an allocation that would hold more than this many bytes.
  std::atomic<std::uint64_t> limit{UINT64_MAX};

  static std::size_t mapping_bytes(std::uint64_t bytes) {
    auto const page = static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
    return static_cast<std::size_t>((std::max<std::uint64_t>(bytes, 1) + page - 1) / page * page);
  }

  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t alignment,
                               std::uintptr_t stream, void** out) {
    auto& self = *static_cast<Application*>(state);
    expect(stream == 0, "a host block was stream-ordered");
    ++self.attempts;
    if (self.refuse || self.live.load() + bytes > self.limit.load()) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    void* block = nullptr;
    switch (self.memory) {
      case Memory::pinned:
        if (cudaHostAlloc(&block, std::max<std::uint64_t>(bytes, 1),
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
          return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
        }
        break;
      case Memory::registered: {
        auto const length = mapping_bytes(bytes);
        block = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (block == MAP_FAILED) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
        if (cudaHostRegister(block, length, cudaHostRegisterMapped) != cudaSuccess) {
          munmap(block, length);
          return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
        }
        break;
      }
      case Memory::pageable:
        block = std::aligned_alloc(alignment, (std::max<std::uint64_t>(bytes, 1) + alignment - 1) /
                                                  alignment * alignment);
        if (block == nullptr) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
        break;
    }
    expect(reinterpret_cast<std::uintptr_t>(block) % alignment == 0, "host block alignment");
    {
      std::lock_guard lock{self.mutex};
      self.blocks.emplace(block, bytes);
    }
    ++self.allocations;
    auto const now = self.live += bytes;
    auto peak = self.peak.load();
    while (now > peak && !self.peak.compare_exchange_weak(peak, now)) {
    }
    *out = block;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  static void deallocate(void* state, void* pointer, std::uint64_t bytes, std::uint64_t,
                         std::uintptr_t stream) {
    auto& self = *static_cast<Application*>(state);
    expect(stream == 0, "a host block was freed in stream order");
    {
      std::lock_guard lock{self.mutex};
      auto const found = self.blocks.find(pointer);
      expect(found != self.blocks.end() && found->second == bytes, "foreign host block");
      self.blocks.erase(found);
    }
    self.live -= bytes;
    ++self.deallocations;
    switch (self.memory) {
      case Memory::pinned:
        expect(cudaFreeHost(pointer) == cudaSuccess, "host block free");
        break;
      case Memory::registered:
        expect(cudaHostUnregister(pointer) == cudaSuccess, "host block unregister");
        munmap(pointer, mapping_bytes(bytes));
        break;
      case Memory::pageable:
        std::free(pointer);
        break;
    }
  }
  static void release(void* state) { ++static_cast<Application*>(state)->releases; }

  cugeo_geometry_cudf_allocator callbacks() {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST;
    value.user_data = this;
    value.allocate = allocate;
    value.deallocate = deallocate;
    value.release = release;
    return value;
  }
};

void allocator_abi() {
  Application application;
  auto const refused = [&](cugeo_geometry_cudf_allocator const& value, cugeo_geometry_cudf_status want) {
    try {
      HostAllocator allocator{value};
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      return error.status() == want;
    }
    return false;
  };
  auto value = application.callbacks();
  value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
  expect(refused(value, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT), "a device allocator taken as host");
  value = application.callbacks();
  value.deallocate = nullptr;
  expect(refused(value, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT), "a host allocator without deallocate");
  value = application.callbacks();
  value.reserved[2] = 1;
  expect(refused(value, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO), "nonzero reserved word");
  value = application.callbacks();
  value.struct_size = 0;
  expect(refused(value, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT), "another descriptor size");
  {
    auto const callbacks = application.callbacks();
    HostAllocator unpublished{callbacks};
  }
  expect(application.releases.load() == 0, "release called for an unpublished allocator");
}

// The first block is checked: pageable memory is returned to its allocator
// and refused with the reason; registered memory is accepted.
void first_block_check() {
  {
    Application pageable{Memory::pageable};
    auto const callbacks = pageable.callbacks();
    HostAllocator allocator{callbacks};
    std::string reason;
    try {
      static_cast<void>(allocator.allocate(4096, rmm::CUDA_ALLOCATION_ALIGNMENT));
    } catch (HostAllocationFailed const& error) {
      reason = error.what();
    }
    expect(reason.find("not page-locked") != std::string::npos, "pageable block not refused");
    expect(pageable.allocations.load() == 1 && pageable.deallocations.load() == 1 &&
               pageable.blocks.empty(),
           "a refused block was not returned to its allocator");
    expect(allocator.used_bytes() == 0 && allocator.peak_bytes() == 0, "a refused block charged");
    bool named = false;
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const status = cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
      static_cast<void>(allocator.allocate(64, rmm::CUDA_ALLOCATION_ALIGNMENT));
    });
    named = std::strstr(diagnostic.message, "not page-locked") != nullptr;
    expect(status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED && named,
           "a refused block is not CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED naming the reason");
  }
  {
    Application registered{Memory::registered};
    auto const callbacks = registered.callbacks();
    HostAllocator allocator{callbacks};
    auto* block = allocator.allocate(5000, rmm::CUDA_ALLOCATION_ALIGNMENT);
    expect(block != nullptr && allocator.used_bytes() == 5000, "registered block refused");
    allocator.deallocate(block, 5000, rmm::CUDA_ALLOCATION_ALIGNMENT);
    expect(registered.blocks.empty() && allocator.used_bytes() == 0, "registered block kept");
  }
}

// A failed query of the first block is the driver's failure, classified by
// its owner (cuda_status.hpp): exhaustion is CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED and any
// other error CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, never the allocator's refusal. The
// driver's answer that a page-locked block has no device address
// (CUDA_ERROR_INVALID_VALUE) is that refusal, CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED;
// first_block_check covers the memory-type query's answer with pageable
// memory. The cugeo-geometry-cuda child's callbacks report the same classes. Each
// way the block goes back to its allocator uncharged, and once the queries
// succeed the next allocation is served.
void first_block_query_failures() {
  constexpr std::size_t kBytes = 4096;
  constexpr std::size_t kAlignment = rmm::CUDA_ALLOCATION_ALIGNMENT;
  struct Case {
    char const* name;
    BlockQuery query;
    CUresult error;
    cugeo_geometry_cudf_status status;
    cugeo_geometry_cuda_status child;
  };
  constexpr Case cases[] = {
      {"memory type, exhausted", BlockQuery::memory_type, CUDA_ERROR_OUT_OF_MEMORY,
       CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDA_CAPACITY},
      {"memory type, unknown error", BlockQuery::memory_type, CUDA_ERROR_UNKNOWN,
       CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR},
      {"device address, exhausted", BlockQuery::device_address, CUDA_ERROR_OUT_OF_MEMORY,
       CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDA_CAPACITY},
      {"device address, unknown error", BlockQuery::device_address, CUDA_ERROR_UNKNOWN,
       CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR},
      {"device address, not mapped", BlockQuery::device_address, CUDA_ERROR_INVALID_VALUE,
       CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED},
  };
  for (auto const& each : cases) {
    auto const check = [&](bool condition, char const* message) {
      if (!condition) std::cerr << "pinned_staging_router_test: case " << each.name << '\n';
      expect(condition, message);
    };
    Application application;
    auto const callbacks = application.callbacks();
    auto allocator = std::make_shared<HostAllocator>(callbacks);
    cugeo::geometry::cudf::detail::SpatialChildPinnedAllocator child{allocator};
    failing_query = each.query;
    failing_error = each.error;
    failed_queries = 0;
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const status = cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
      static_cast<void>(allocator->allocate(kBytes, kAlignment));
    });
    void* lent = &application;
    auto const child_status =
        child.callbacks().allocate(child.callbacks().user_data, kBytes, kAlignment, &lent);
    auto const injected = failed_queries;
    failing_query = BlockQuery::none;
    check(injected != 0, "the first-block query was not reached");
    check(status == each.status, "a failed first-block query reported by the wrong class");
    check(child_status == each.child && lent == nullptr,
          "the child's allocator reported a failed first-block query by the wrong class");
    check(application.allocations.load() == 2 && application.deallocations.load() == 2 &&
              application.blocks.empty(),
          "a block whose check failed was not returned to its allocator");
    check(allocator->used_bytes() == 0 && allocator->peak_bytes() == 0,
          "a block whose check failed was charged");
    auto* block = allocator->allocate(kBytes, kAlignment);
    check(block != nullptr && allocator->used_bytes() == kBytes,
          "an allocation after a failed first-block query was refused");
    allocator->deallocate(block, kBytes, kAlignment);
  }
}

// A refusal is reported without allocating: with the heap refusing too, it is
// still CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED naming the allocator's refusal.
void refusal_report_survives_a_refusing_heap() {
  Application application;
  application.refuse = true;
  auto const callbacks = application.callbacks();
  HostAllocator allocator{callbacks};
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const status = cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
    cugeo::geometry::cudf::test::RefusingHeap const refusing;
    static_cast<void>(allocator.allocate(4096, rmm::CUDA_ALLOCATION_ALIGNMENT));
  });
  expect(status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED &&
             std::strstr(diagnostic.message, "host allocator refused 4096 bytes") != nullptr,
         "a host allocator refusal under a refusing heap is not CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED");
  expect(application.allocations.load() == 0 && allocator.used_bytes() == 0,
         "a refused host allocation was charged");
}

// A lent block released in stream order on a bound thread goes back to its
// allocator only after the work enqueued on the release stream before the
// release completes, without blocking the releasing thread
// (pinned_staging_router.hpp; include/cugeo/geometry/cudf/api.h host_allocator).
// A refusal while blocks wait is retried once after they are returned, and
// the binding returns every block before it ends.
void lent_blocks_return_behind_their_release_stream() {
  constexpr std::size_t kBlock = 4096;
  constexpr std::size_t kAlignment = rmm::CUDA_ALLOCATION_ALIGNMENT;
  Application application;
  application.limit = 3 * kBlock;
  auto allocator = std::make_shared<HostAllocator>(application.callbacks());
  rmm::cuda_stream stream;
  ::cuda::stream_ref const ordered{stream.value()};
  auto const waits = host_staging_release_waits();
  std::uint64_t waits_at_end = 0;
  StreamGate tail;
  std::thread tail_opener;
  {
    HostStagingBinding binding{allocator.get()};
    auto routed = ::cudf::get_pinned_memory_resource();
    StreamGate gate{stream.value()};
    for (int i = 0; i < 3; ++i) {
      auto* block = routed.allocate(ordered, kBlock, kAlignment);
      routed.deallocate(ordered, block, kBlock, kAlignment);
    }
    expect(gate.wait_entered(), "the release stream did not reach the gate");
    expect(application.live.load() == 3 * kBlock && application.deallocations.load() == 0,
           "a lent block went back before the work enqueued before its release completed");
    expect(host_staging_release_waits() == waits, "a release on a bound thread blocked it");

    std::thread opener([&] {
      while (host_staging_release_waits() == waits && !gate.expired()) {
        std::this_thread::yield();
      }
      gate.open();
    });
    auto* block = routed.allocate(ordered, kBlock, kAlignment);
    opener.join();
    expect(!gate.expired(), "the retry did not wait for the deferred blocks");
    expect(application.live.load() == kBlock && application.deallocations.load() == 3,
           "a refused allocation was not retried after the deferred blocks went back");
    expect(host_staging_release_waits() > waits && host_staging_release_waits() <= waits + 3,
           "the retry waited for other than the deferred blocks");

    expect(tail.hold(stream.value()) == cudaSuccess, "hold the release stream");
    routed.deallocate(ordered, block, kBlock, kAlignment);
    expect(application.deallocations.load() == 3,
           "a lent block went back before the work enqueued before its release completed");
    waits_at_end = host_staging_release_waits();
    tail_opener = std::thread([&] {
      while (host_staging_release_waits() == waits_at_end && !tail.expired()) {
        std::this_thread::yield();
      }
      tail.open();
    });
  }
  tail_opener.join();
  expect(!tail.expired(), "the binding ended without waiting for its deferred block");
  expect(application.live.load() == 0 && application.deallocations.load() == 4,
         "a binding ended with a lent block not returned");
  expect(host_staging_release_waits() == waits_at_end + 1,
         "the binding's end waited other than once for its one pending block");
}

// A pooled host allocator: deallocate makes the block available at once and
// makes no CUDA call, so a block returned twice or never shows in its counts.
struct PooledHost final {
  std::mutex mutex;
  std::vector<void*> free_list;
  std::map<void*, bool> lent;
  int returns = 0;
  int bad_returns = 0;

  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t, std::uint64_t, std::uintptr_t,
                               void** out) {
    auto& self = *static_cast<PooledHost*>(state);
    std::lock_guard lock{self.mutex};
    if (self.free_list.empty()) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    *out = self.free_list.back();
    self.free_list.pop_back();
    self.lent[*out] = true;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  static void deallocate(void* state, void* pointer, std::uint64_t, std::uint64_t,
                         std::uintptr_t) {
    auto& self = *static_cast<PooledHost*>(state);
    std::lock_guard lock{self.mutex};
    auto found = self.lent.find(pointer);
    if (found == self.lent.end() || !found->second) {
      ++self.bad_returns;
      return;
    }
    found->second = false;
    self.free_list.push_back(pointer);
    ++self.returns;
  }
  static void release(void*) {}

  cugeo_geometry_cudf_allocator callbacks() {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST;
    value.user_data = this;
    value.allocate = allocate;
    value.deallocate = deallocate;
    value.release = release;
    return value;
  }
};

// A deferred block whose release stream completed, queued before one whose
// release stream has not, goes back exactly once at the thread's next routed
// free; the pending one stays queued through later routed allocations and
// frees and goes back exactly once when the binding ends
// (include/cugeo/geometry/cudf/api.h host_allocator: every lent block goes back
// through deallocate once).
void completed_deferred_block_before_a_pending_one() {
  constexpr std::size_t kBlock = 4096;
  constexpr int kBlocks = 4;
  constexpr std::size_t kAlignment = rmm::CUDA_ALLOCATION_ALIGNMENT;
  PooledHost pool;
  std::vector<void*> backing;
  for (int i = 0; i < kBlocks; ++i) {
    void* block = nullptr;
    expect(cudaHostAlloc(&block, kBlock, cudaHostAllocPortable | cudaHostAllocMapped) ==
               cudaSuccess,
           "pooled host block");
    backing.push_back(block);
    pool.free_list.push_back(block);
  }
  auto allocator = std::make_shared<HostAllocator>(pool.callbacks());
  rmm::cuda_stream first_stream;
  rmm::cuda_stream second_stream;
  ::cuda::stream_ref const first{first_stream.value()};
  ::cuda::stream_ref const second{second_stream.value()};
  StreamGate tail;
  std::thread tail_opener;
  {
    HostStagingBinding binding{allocator.get()};
    auto routed = ::cudf::get_pinned_memory_resource();
    auto* completed = routed.allocate(first, kBlock, kAlignment);
    auto* pending = routed.allocate(second, kBlock, kAlignment);
    {
      StreamGate gate{first_stream.value()};
      routed.deallocate(first, completed, kBlock, kAlignment);
      expect(pool.returns == 0,
             "a lent block went back before the work enqueued before its release completed");
      gate.open();
      expect(cudaStreamSynchronize(first_stream.value()) == cudaSuccess,
             "synchronize the first release stream");
    }
    expect(tail.hold(second_stream.value()) == cudaSuccess, "hold the second release stream");
    routed.deallocate(second, pending, kBlock, kAlignment);
    expect(pool.returns == 1 && pool.bad_returns == 0,
           "a completed deferred block did not go back exactly once");
    for (int i = 0; i < 2; ++i) {
      auto* block = routed.allocate(second, kBlock, kAlignment);
      routed.deallocate(second, block, kBlock, kAlignment);
    }
    expect(pool.returns == 1 && pool.bad_returns == 0,
           "a deferred block went back twice or before its release stream completed");
    auto const waits = host_staging_release_waits();
    tail_opener = std::thread([&, waits] {
      while (host_staging_release_waits() == waits && !tail.expired()) {
        std::this_thread::yield();
      }
      tail.open();
    });
  }
  tail_opener.join();
  expect(!tail.expired(), "the binding ended without waiting for its pending blocks");
  expect(pool.bad_returns == 0 && pool.returns == kBlocks &&
             pool.free_list.size() == static_cast<std::size_t>(kBlocks),
         "a binding ended with a lent block not returned exactly once");
  for (auto* block : backing) expect(cudaFreeHost(block) == cudaSuccess, "pooled host block free");
}

// A refusal that persists after the refused thread's deferred blocks went
// back fails as the allocator's refusal (HostAllocationFailed, the call's
// CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED): the allocator was asked twice, and every
// deferred block was returned first (pinned_staging_router.hpp).
void refusal_after_returning_deferred_blocks() {
  constexpr std::size_t kBlock = 4096;
  constexpr std::size_t kAlignment = rmm::CUDA_ALLOCATION_ALIGNMENT;
  Application application;
  auto allocator = std::make_shared<HostAllocator>(application.callbacks());
  rmm::cuda_stream stream;
  ::cuda::stream_ref const ordered{stream.value()};
  {
    HostStagingBinding binding{allocator.get()};
    auto routed = ::cudf::get_pinned_memory_resource();
    StreamGate gate{stream.value()};
    for (int i = 0; i < 2; ++i) {
      auto* block = routed.allocate(ordered, kBlock, kAlignment);
      routed.deallocate(ordered, block, kBlock, kAlignment);
    }
    expect(application.deallocations.load() == 0,
           "a lent block went back before the work enqueued before its release completed");
    application.limit = kBlock - 1;
    auto const attempts = application.attempts.load();
    auto const waits = host_staging_release_waits();
    std::thread opener([&] {
      while (host_staging_release_waits() == waits && !gate.expired()) {
        std::this_thread::yield();
      }
      gate.open();
    });
    bool refused = false;
    try {
      static_cast<void>(routed.allocate(ordered, kBlock, kAlignment));
    } catch (HostAllocationFailed const&) {
      refused = true;
    }
    opener.join();
    expect(refused, "a refusal after the retry did not surface as HostAllocationFailed");
    expect(application.attempts.load() == attempts + 2,
           "a refused allocation was not asked exactly once more");
    expect(application.live.load() == 0 && application.deallocations.load() == 2,
           "a deferred block was not returned before the retry");
  }
  expect(application.live.load() == 0, "a binding ended with a lent block not returned");
}

// What config_default_pinned_memory_resource returns after the application
// sets its resource, with or without a binding cycle in between. Run in a
// child process: libcudf's default resource is created once per process.
bool default_pool_configurable(bool bind) {
  CountingPinned::State state;
  CountingPinned resource{state};
  ::cudf::set_pinned_memory_resource(resource);
  if (bind) {
    Application application;
    auto const callbacks = application.callbacks();
    auto allocator = std::make_shared<HostAllocator>(callbacks);
    HostStagingBinding binding{allocator.get()};
  }
  return ::cudf::config_default_pinned_memory_resource(::cudf::pinned_mr_options{});
}

int child_result(bool bind) {
  auto const child = fork();
  if (child == 0) _exit(default_pool_configurable(bind) ? 1 : 0);
  int status = 0;
  expect(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status),
         "default pool probe process");
  return WEXITSTATUS(status);
}

}

int main() {
  // Before this process touches CUDA or libcudf (fork).
  auto const configurable_unbound = child_result(false);
  expect(child_result(true) == configurable_unbound,
         "binding changed whether libcudf's default pinned pool exists");

  expect(cudaFree(nullptr) == cudaSuccess, "CUDA context");
  allocator_abi();
  first_block_check();
  first_block_query_failures();
  refusal_report_survives_a_refusing_heap();
  lent_blocks_return_behind_their_release_stream();
  completed_deferred_block_before_a_pending_one();
  refusal_after_returning_deferred_blocks();

  CountingPinned::State process_state;
  CountingPinned process{process_state};
  ::cudf::set_pinned_memory_resource(process);
  constexpr std::size_t kThreshold = 12345;
  ::cudf::set_allocate_host_as_pinned_threshold(kThreshold);
  rmm::host_device_async_resource_ref const application_resource{process};
  auto const application_state = [&](char const* where) {
    if (::cudf::get_pinned_memory_resource() != application_resource ||
        ::cudf::get_allocate_host_as_pinned_threshold() != kThreshold) {
      std::cerr << "pinned_staging_router_test: after " << where << '\n';
      std::exit(1);
    }
    ++checks;
  };
  ::cuda::stream_ref const stream{cudaStream_t{}};

  // Unbound: the application's resource, untouched.
  application_state("start");
  auto passed = ::cudf::get_pinned_memory_resource();
  auto* block = passed.allocate(stream, 4096, rmm::CUDA_ALLOCATION_ALIGNMENT);
  passed.deallocate(stream, block, 4096, rmm::CUDA_ALLOCATION_ALIGNMENT);
  expect(process_state.allocations.load() == 1 && process_state.deallocations.load() == 1,
         "unbound allocation not the application's");

  Application application;
  {
    auto const callbacks = application.callbacks();
    auto allocator = std::make_shared<HostAllocator>(callbacks);
    allocator->arm_release();
    void* first = nullptr;
    void* second = nullptr;
    auto routed = ::cudf::get_pinned_memory_resource();
    {
      HostStagingBinding binding{allocator.get()};
      expect(cugeo::geometry::cudf::detail::host_staging_bound(), "binding not visible");
      routed = ::cudf::get_pinned_memory_resource();
      expect(routed != application_resource, "no router during a binding");
      expect(::cudf::get_allocate_host_as_pinned_threshold() == kThreshold, "threshold changed");
      first = routed.allocate(stream, 1000, rmm::CUDA_ALLOCATION_ALIGNMENT);
      second = routed.allocate_sync(5000, rmm::CUDA_ALLOCATION_ALIGNMENT);
      expect(allocator->used_bytes() == 6000 && application.live.load() == 6000,
             "bound bytes not charged at their size");
      // Another thread's allocation passes through to the application.
      std::thread([&] {
        auto* other = routed.allocate(stream, 128, rmm::CUDA_ALLOCATION_ALIGNMENT);
        routed.deallocate(stream, other, 128, rmm::CUDA_ALLOCATION_ALIGNMENT);
      }).join();
      expect(process_state.allocations.load() == 2, "unbound thread not passed through");
      application.refuse = true;
      bool threw = false;
      try {
        static_cast<void>(routed.allocate(stream, 64, rmm::CUDA_ALLOCATION_ALIGNMENT));
      } catch (HostAllocationFailed const&) {
        threw = true;
      }
      application.refuse = false;
      expect(threw, "a refusal did not surface as HostAllocationFailed");
    }
    application_state("a binding");
    expect(!cugeo::geometry::cudf::detail::host_staging_bound(), "binding outlived its scope");
    expect(process_state.allocations.load() == 2, "a bound allocation reached the application");
    expect(allocator->peak_bytes() == application.peak.load() && allocator->peak_bytes() == 6000,
           "peak differs from the allocator's high-water mark");
    auto const unbound_waits = host_staging_release_waits();
    std::thread([&] { routed.deallocate(stream, first, 1000, rmm::CUDA_ALLOCATION_ALIGNMENT); })
        .join();
    expect(allocator->used_bytes() == 5000 && application.live.load() == 5000,
           "a free from another thread after the binding missed its allocator");
    expect(host_staging_release_waits() == unbound_waits + 1,
           "a free on an unbound thread did not synchronize its stream");

    // A libcudf host vector under the threshold keeps the resource it
    // allocated from (rmm_host_allocator) and frees through it after the
    // restore.
    {
      std::optional<::cudf::detail::host_vector<std::int32_t>> vector;
      {
        HostStagingBinding binding{allocator.get()};
        vector.emplace(1000, ::cudf::detail::get_host_allocator<std::int32_t>(1000, stream));
      }
      application_state("a binding that left a libcudf vector");
      expect(allocator->used_bytes() == 9000, "a libcudf vector under the threshold not lent");
      auto const freed = process_state.deallocations.load();
      vector.reset();
      expect(allocator->used_bytes() == 5000 && process_state.deallocations.load() == freed,
             "a libcudf vector freed after the restore missed its allocator");
    }

    // An exception leaving a bound call restores the application's resource.
    try {
      HostStagingBinding binding{allocator.get()};
      throw std::runtime_error{"call failed"};
    } catch (std::runtime_error const&) {
    }
    application_state("a throwing binding");

    // Overlapping bindings on two threads: restored once both ended.
    {
      std::atomic<int> stage{0};
      std::thread other([&] {
        HostStagingBinding binding{allocator.get()};
        stage = 1;
        while (stage.load() != 2) std::this_thread::yield();
      });
      while (stage.load() != 1) std::this_thread::yield();
      {
        HostStagingBinding binding{allocator.get()};
      }
      expect(::cudf::get_pinned_memory_resource() != application_resource,
             "restored while another thread was bound");
      stage = 2;
      other.join();
    }
    application_state("overlapping bindings");
    expect(allocator->staging_routed(), "routing recorded as displaced");

    // Under the pinned-host fallback a bound refusal takes no pageable block.
    expect(cugeo::geometry::cudf::detail::install_process_pinned_host_fallback(),
           "fallback not installed while unbound");
    auto const fallback_resource = ::cudf::get_pinned_memory_resource();
    auto const pageable = cugeo::geometry::cudf::detail::installed_process_pinned_host_fallback()
                              ->stats()
                              .pageable_allocations;
    {
      HostStagingBinding binding{allocator.get()};
      auto bound = ::cudf::get_pinned_memory_resource();
      auto* third = bound.allocate(stream, 300, rmm::CUDA_ALLOCATION_ALIGNMENT);
      expect(allocator->used_bytes() == 5300, "a bound block under the fallback not lent");
      bound.deallocate(stream, third, 300, rmm::CUDA_ALLOCATION_ALIGNMENT);
      application.refuse = true;
      bool threw = false;
      try {
        static_cast<void>(bound.allocate(stream, 64, rmm::CUDA_ALLOCATION_ALIGNMENT));
      } catch (HostAllocationFailed const&) {
        threw = true;
      }
      application.refuse = false;
      expect(threw, "the fallback served a host allocator's refusal");
    }
    expect(::cudf::get_pinned_memory_resource() == fallback_resource, "fallback not restored");
    expect(cugeo::geometry::cudf::detail::installed_process_pinned_host_fallback()
                   ->stats()
                   .pageable_allocations == pageable,
           "a bound refusal took a pageable block");

    // An application resource set during a binding stays, and is recorded.
    CountingPinned::State later_state;
    CountingPinned later{later_state};
    {
      HostStagingBinding binding{allocator.get()};
      ::cudf::set_pinned_memory_resource(later);
    }
    expect(::cudf::get_pinned_memory_resource() == rmm::host_device_async_resource_ref{later},
           "the application's later resource replaced");
    expect(!allocator->staging_routed(), "displacement not recorded");
    routed.deallocate_sync(second, 5000, rmm::CUDA_ALLOCATION_ALIGNMENT);
    expect(allocator->used_bytes() == 0 && application.live.load() == 0,
           "a block freed after displacement missed its allocator");
    expect(application.releases.load() == 0, "released while referenced");

    // Sirius's order, against the contract: it sets its resource during a
    // call, keeping the router as the previous one, and sets that back at
    // shutdown. The violation is recorded; afterwards every call leaves
    // exactly the resource the application set.
    CountingPinned::State sirius_state;
    CountingPinned sirius{sirius_state};
    auto captured = ::cudf::get_pinned_memory_resource();
    {
      Application second;
      auto const second_callbacks = second.callbacks();
      auto second_allocator = std::make_shared<HostAllocator>(second_callbacks);
      {
        HostStagingBinding binding{second_allocator.get()};
        captured = ::cudf::set_pinned_memory_resource(sirius);
      }
      expect(::cudf::get_pinned_memory_resource() == rmm::host_device_async_resource_ref{sirius},
             "Sirius's resource replaced");
      expect(!second_allocator->staging_routed(), "a set during a call not recorded");
      ::cudf::set_pinned_memory_resource(captured);
      Application third;
      auto const third_callbacks = third.callbacks();
      auto third_allocator = std::make_shared<HostAllocator>(third_callbacks);
      {
        HostStagingBinding binding{third_allocator.get()};
        auto bound = ::cudf::get_pinned_memory_resource();
        auto* block = bound.allocate(stream, 256, rmm::CUDA_ALLOCATION_ALIGNMENT);
        expect(third.live.load() == 256, "a call after the shutdown restore not lent");
        bound.deallocate(stream, block, 256, rmm::CUDA_ALLOCATION_ALIGNMENT);
      }
      expect(::cudf::get_pinned_memory_resource() == captured,
             "the resource the application set back replaced");
      expect(third_allocator->staging_routed(), "a call within the contract recorded");
      auto const passed_before = later_state.allocations.load();
      auto* unbound = captured.allocate(stream, 64, rmm::CUDA_ALLOCATION_ALIGNMENT);
      captured.deallocate(stream, unbound, 64, rmm::CUDA_ALLOCATION_ALIGNMENT);
      expect(later_state.allocations.load() == passed_before + 1 && sirius_state.allocations == 0,
             "an unbound allocation through the restored router not passed through");
    }
    ::cudf::set_pinned_memory_resource(process);
  }
  expect(application.releases.load() == 1, "release not called once");
  expect(application.blocks.empty(), "blocks never returned");
  std::cout << "pinned_staging_router_test: " << checks
            << " checks; default pool configurable after the application's resource: "
            << configurable_unbound << '\n';
  return 0;
}
