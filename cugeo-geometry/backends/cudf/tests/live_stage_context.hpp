// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "stage_program_builder.hpp"
#include "fixtures/stage_oracle/stage_oracle.inc"
#include "fixtures/stage_oracle/parity/oracle.inc"
#include "stage_plan/stage_runtime.hpp"

#include "device_memory_pool.hpp"
#include "live_stage_router_coverage.hpp"
#include "pinned_host_fallback.hpp"
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/native_test_context.hpp"
#include "support/sdk_identity.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda.h>
#include <cuda/stream_ref>
#include <cuda_runtime_api.h>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>

#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

namespace {

namespace sb = cugeo::geometry::cudf::test::stage_builder;
namespace oracle = stage_oracle;
using sb::AggKind;
using sb::StageProgramBuilder;
namespace trip = sb::trip;
namespace zone = sb::zone;

constexpr std::uint64_t kMiB = 1024 * 1024;

int g_checks = 0;
// Stage programs executed (Executor::run); the section runner reports it.
std::atomic<std::uint64_t> g_executions{0};

#define CHECK(condition, ...)                                                  \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::fprintf(stderr, "CHECK FAILED %s:%d: %s: ", __FILE__, __LINE__,      \
                   #condition);                                                \
      std::fprintf(stderr, __VA_ARGS__);                                       \
      std::fprintf(stderr, "\n");                                              \
      std::abort();                                                            \
    }                                                                          \
  } while (false)

void cuda_check(CUresult status) { CHECK(status == CUDA_SUCCESS, "CUresult %d", status); }

// CUGEO_GEOMETRY_CUDF_TEST_INT64_TEXT=1 reruns a binary's cases with text in libcudf's
// Int64 (large-string) offsets. TableImport imports text columns with Int64
// offsets that start nonzero, as a sliced view's do. Every execution's READ
// widens its bound text columns. LIBCUDF_LARGE_STRINGS_THRESHOLD=1 makes
// every libcudf strings result of at least one byte Int64 too. Results must
// not change.
bool int64_text_mode() {
  static bool const enabled = [] {
    auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_TEST_INT64_TEXT");
    if (value == nullptr || std::string_view{value} != "1") return false;
    CHECK(::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD", "1", 1) == 0, "large-strings threshold");
    std::printf("text in Int64 (large-string) offsets\n");
    return true;
  }();
  return enabled;
}

// An application's device allocator over its own stream-ordered pool, with
// a budget it refuses past, tracking the bytes it lends independently of the
// context: live and high-water bytes, each allocation charged as a context
// charges it (rounded up to CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES). available
// reports `reserve`, or, with report_pool_reserve, the pool's free reserve.
struct ApplicationAllocator final {
  explicit ApplicationAllocator(CUmemoryPool handle, bool pool_reserve = false)
      : pool(handle), report_pool_reserve(pool_reserve) {}
  ApplicationAllocator(ApplicationAllocator const&) = delete;
  ApplicationAllocator& operator=(ApplicationAllocator const&) = delete;

  static std::uint64_t charged(std::uint64_t bytes) {
    constexpr std::uint64_t granule = CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES;
    return (bytes + granule - 1) / granule * granule;
  }

  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t alignment,
                               std::uintptr_t stream, void** out) {
    auto& self = *static_cast<ApplicationAllocator*>(state);
    auto const charge = charged(bytes);
    if (self.live.load() + charge > self.budget.load()) {
      ++self.refusals;
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    CUdeviceptr pointer{};
    if (cuMemAllocFromPoolAsync(&pointer, std::max<std::uint64_t>(bytes, 1), self.pool,
                                reinterpret_cast<CUstream>(stream)) != CUDA_SUCCESS) {
      ++self.refusals;
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    CHECK(alignment != 0 && pointer % alignment == 0, "allocator alignment %llu",
          static_cast<unsigned long long>(alignment));
    {
      std::lock_guard lock{self.mutex};
      self.sizes.emplace(reinterpret_cast<void*>(pointer), bytes);
    }
    auto const now = self.live += charge;
    auto peak = self.peak.load();
    while (now > peak && !self.peak.compare_exchange_weak(peak, now)) {
    }
    ++self.allocations;
    self.allocated_bytes += charge;
    *out = reinterpret_cast<void*>(pointer);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }

  static void deallocate(void* state, void* pointer, std::uint64_t bytes, std::uint64_t,
                         std::uintptr_t stream) {
    auto& self = *static_cast<ApplicationAllocator*>(state);
    {
      std::lock_guard lock{self.mutex};
      auto const found = self.sizes.find(pointer);
      CHECK(found != self.sizes.end() && found->second == bytes, "foreign deallocation");
      self.sizes.erase(found);
    }
    CHECK(cuMemFreeAsync(reinterpret_cast<CUdeviceptr>(pointer),
                         reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS,
          "application pool free");
    self.live -= charged(bytes);
  }

  static void release(void* state) { ++static_cast<ApplicationAllocator*>(state)->releases; }

  static cugeo_geometry_cudf_status available(void* state, std::uint64_t* bytes) {
    auto const& self = *static_cast<ApplicationAllocator*>(state);
    if (!self.report_pool_reserve) {
      *bytes = self.reserve.load();
      return CUGEO_GEOMETRY_CUDF_SUCCESS;
    }
    cuuint64_t reserved{};
    cuuint64_t used{};
    if (cuMemPoolGetAttribute(self.pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &reserved) !=
            CUDA_SUCCESS ||
        cuMemPoolGetAttribute(self.pool, CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &used) !=
            CUDA_SUCCESS) {
      return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
    }
    *bytes = reserved > used ? reserved - used : 0;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }

  cugeo_geometry_cudf_allocator callbacks() {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
    value.user_data = this;
    value.allocate = allocate;
    value.deallocate = deallocate;
    value.release = release;
    value.available = available;
    return value;
  }

  CUmemoryPool pool{};
  bool const report_pool_reserve;
  std::atomic<std::uint64_t> budget{UINT64_MAX};
  std::atomic<std::uint64_t> live{0};
  std::atomic<std::uint64_t> peak{0};
  std::atomic<std::uint64_t> allocations{0};
  std::atomic<std::uint64_t> allocated_bytes{0};
  std::atomic<std::uint64_t> refusals{0};
  std::atomic<int> releases{0};
  std::atomic<std::uint64_t> reserve{0};
  std::mutex mutex;
  std::unordered_map<void*, std::uint64_t> sizes;
};

// An application's host allocator, with the bytes it lends tracked
// independently of the context, each at the size requested. Its blocks are
// page-locked, portable and mapped (cuMemHostAlloc), or, `registered`,
// anonymous mappings page-locked and mapped by cuMemHostRegister without the
// portable flag, as cuCascade's allocator on a NUMA node of a one-GPU host
// makes them.
struct ApplicationPinnedAllocator final {
  explicit ApplicationPinnedAllocator(bool registered_blocks) : registered{registered_blocks} {}
  ApplicationPinnedAllocator(ApplicationPinnedAllocator const&) = delete;
  ApplicationPinnedAllocator& operator=(ApplicationPinnedAllocator const&) = delete;

  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t alignment,
                               std::uintptr_t stream, void** out) {
    auto& self = *static_cast<ApplicationPinnedAllocator*>(state);
    CHECK(stream == 0, "a host block was stream-ordered");
    void* block = nullptr;
    if (self.registered) {
      auto const length = mapping_bytes(bytes);
      block = ::mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (block == MAP_FAILED) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
      if (cuMemHostRegister(block, length, CU_MEMHOSTREGISTER_DEVICEMAP) != CUDA_SUCCESS) {
        ::munmap(block, length);
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
      }
    } else if (cuMemHostAlloc(&block, std::max<std::uint64_t>(bytes, 1),
                              CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP) !=
               CUDA_SUCCESS) {
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    CHECK(alignment != 0 && reinterpret_cast<std::uintptr_t>(block) % alignment == 0,
          "host allocator alignment %llu", static_cast<unsigned long long>(alignment));
    {
      std::lock_guard lock{self.mutex};
      self.sizes.emplace(block, bytes);
    }
    auto const now = self.live += bytes;
    auto peak = self.peak.load();
    while (now > peak && !self.peak.compare_exchange_weak(peak, now)) {
    }
    ++self.allocations;
    *out = block;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }

  static void deallocate(void* state, void* pointer, std::uint64_t bytes, std::uint64_t,
                         std::uintptr_t stream) {
    auto& self = *static_cast<ApplicationPinnedAllocator*>(state);
    CHECK(stream == 0, "a host block was freed in stream order");
    {
      std::lock_guard lock{self.mutex};
      auto const found = self.sizes.find(pointer);
      CHECK(found != self.sizes.end() && found->second == bytes, "foreign host deallocation");
      self.sizes.erase(found);
    }
    self.live -= bytes;
    if (self.registered) {
      CHECK(cuMemHostUnregister(pointer) == CUDA_SUCCESS, "host block unregister");
      CHECK(::munmap(pointer, mapping_bytes(bytes)) == 0, "host block unmap");
    } else {
      CHECK(cuMemFreeHost(pointer) == CUDA_SUCCESS, "host block free");
    }
  }

  static std::size_t mapping_bytes(std::uint64_t bytes) {
    auto const page = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
    return static_cast<std::size_t>((std::max<std::uint64_t>(bytes, 1) + page - 1) / page * page);
  }

  static void release(void* state) {
    ++static_cast<ApplicationPinnedAllocator*>(state)->releases;
  }

  cugeo_geometry_cudf_allocator callbacks() {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST;
    value.user_data = this;
    value.allocate = allocate;
    value.deallocate = deallocate;
    value.release = release;
    return value;
  }

  bool registered;
  std::atomic<std::uint64_t> live{0};
  std::atomic<std::uint64_t> peak{0};
  std::atomic<std::uint64_t> allocations{0};
  std::atomic<int> releases{0};
  std::mutex mutex;
  std::unordered_map<void*, std::uint64_t> sizes;
};

// CUGEO_GEOMETRY_CUDF_TEST_APPLICATION_RESOURCE=1 reruns a binary's cases the way a host
// engine that owns device and pinned host memory (Sirius) runs cugeo-geometry-cudf:
// before the first context the application makes RMM's current device
// resource its own stream-ordered pool, libcudf's pinned resource its own
// counting pinned resource and libcudf's pinned-allocation threshold Sirius's
// (kPinnedThreshold), and every context that names no device_allocator gets
// a device_allocator over the same pool and a host_allocator, over
// registered blocks with CUGEO_GEOMETRY_CUDF_TEST_REGISTERED_HOST=1.
//
// After every call the tests make (table import, execution, whether it
// succeeds or fails, result transfer and export, context release), libcudf's
// pinned resource is the application's wrapped in the backend's pageable
// fallback, and its threshold is exactly the application's.
//
// The backend must leave the current device resource as it is: libcudf's
// temporaries reach the application resource uncharged
// (libcudf_temporaries_routed = 0). The context's own device bytes go through
// its allocator and are charged once: after each table import and in each
// to_host while the result is held, used_bytes equals what the allocator
// holds for the context and peak_bytes its high-water mark, and at least one
// such sample is nonzero. Its pinned staging comes from its host allocator:
// libcudf's staging stays routed (libcudf_staging_routed = 1), the host
// used_bytes and peak_bytes equal the allocator's live bytes and high-water
// mark at the same samples and at destruction (staging is lent and returned
// within a call, so the samples see used_bytes 0), no allocation reaches the
// application's process pinned resource, and, with
// CUGEO_GEOMETRY_CUDF_TEST_PINNED_CENSUS, the cugeo-geometry-cuda child makes no cudaHostAlloc of
// its own. No context makes the process pool, and at exit every allocator,
// device and host, was released once and holds nothing. With
// CUGEO_GEOMETRY_CUDF_TEST_REQUIRE_BOOLEAN_EXPORT=1 the binary must also have compared at
// least one BOOLEAN device export (live_stage_tables.hpp), and with
// CUGEO_GEOMETRY_CUDF_TEST_REQUIRE_HOST_STAGING=1 lent at least one host block and seen a
// nonzero host peak at a sample. Results
// must not change.
namespace application_resource {

// Pinned allocations outside the application's allocators: the cugeo-geometry-cuda
// child's own cudaHostAlloc calls (it imports the runtime dynamically; libcudf
// and RMM link it statically, which their process resource counts instead).
std::atomic<std::uint64_t> foreign_pins{0};

// Sirius's ::cudf::set_allocate_host_as_pinned_threshold: cuCascade's
// small_pinned_host_memory_resource::MAX_SLAB_SIZE.
constexpr std::size_t kPinnedThreshold = 8192;

// The threshold libcudf has after context creation (include/cugeo/geometry/cudf/api.h,
// host_allocator): the application's, raised to 16 MiB when a visible device
// reads pageable memory through the host's page tables.
std::size_t expected_pinned_threshold() {
  constexpr std::size_t kRaised = std::size_t{16} << 20;
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return kPinnedThreshold;
  }
  for (int device = 0; device < devices; ++device) {
    int host_page_tables = 0;
    if (cudaDeviceGetAttribute(&host_page_tables,
                               cudaDevAttrPageableMemoryAccessUsesHostPageTables,
                               device) == cudaSuccess &&
        host_page_tables != 0) {
      return std::max(kPinnedThreshold, kRaised);
    }
  }
  return kPinnedThreshold;
}

// The application's process pinned resource (::cudf::set_pinned_memory_resource).
class ProcessPinned final {
 public:
  struct State {
    rmm::mr::pinned_host_memory_resource pinned{};
    std::atomic<std::uint64_t> allocations{0};
  };
  explicit ProcessPinned(State& state) noexcept : state_{&state} {}
  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    ++state_->allocations;
    return state_->pinned.allocate(stream, bytes, alignment);
  }
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept {
    state_->pinned.deallocate(stream, pointer, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    ++state_->allocations;
    return state_->pinned.allocate_sync(bytes, alignment);
  }
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
    state_->pinned.deallocate_sync(pointer, bytes, alignment);
  }
  bool operator==(ProcessPinned const& other) const noexcept { return state_ == other.state_; }
  bool operator!=(ProcessPinned const& other) const noexcept { return state_ != other.state_; }
  friend void get_property(ProcessPinned const&, ::cuda::mr::device_accessible) noexcept {}
  friend void get_property(ProcessPinned const&, ::cuda::mr::host_accessible) noexcept {}

 private:
  State* state_;
};

// One context's allocators.
struct Allocators final {
  Allocators(CUmemoryPool pool, bool registered_host) : device(pool, true), host(registered_host) {}
  ApplicationAllocator device;
  ApplicationPinnedAllocator host;
  cugeo_geometry_cudf_allocator device_callbacks{};
  cugeo_geometry_cudf_allocator host_callbacks{};
};

// The application's current device resource: its pool, counting what
// libcudf allocates through it.
struct Application final {
  CUmemoryPool pool{};
  std::atomic<std::uint64_t> temporaries{0};
  std::atomic<std::int64_t> temporaries_live{0};
  std::atomic<std::uint64_t> boolean_exports{0};
  std::atomic<std::uint64_t> device_samples{0};
  std::atomic<std::uint64_t> host_samples{0};
  std::atomic<std::uint64_t> process_checks{0};
  std::uint64_t pins_before{};
  std::mutex mutex;
  std::deque<Allocators> allocators;
  // The live contexts this mode gave allocators.
  std::unordered_map<cugeo_geometry_cudf_context*, Allocators*> live;
  std::unique_ptr<rmm::mr::callback_memory_resource> resource;
  ProcessPinned::State pinned_state;
  std::unique_ptr<ProcessPinned> pinned;

  static void* allocate(std::size_t bytes, ::cuda::stream_ref stream, void* state) {
    auto& self = *static_cast<Application*>(state);
    CUdeviceptr pointer{};
    auto const status = cuMemAllocFromPoolAsync(&pointer, std::max<std::size_t>(bytes, 1),
                                                self.pool,
                                                reinterpret_cast<CUstream>(stream.get()));
    if (status == CUDA_ERROR_OUT_OF_MEMORY) throw rmm::out_of_memory{"application pool"};
    if (status != CUDA_SUCCESS) throw rmm::bad_alloc{"application pool"};
    ++self.temporaries;
    ++self.temporaries_live;
    return reinterpret_cast<void*>(pointer);
  }

  static void deallocate(void* pointer, std::size_t, ::cuda::stream_ref stream, void* state) {
    auto& self = *static_cast<Application*>(state);
    CHECK(cuMemFreeAsync(reinterpret_cast<CUdeviceptr>(pointer),
                         reinterpret_cast<CUstream>(stream.get())) == CUDA_SUCCESS,
          "application pool free");
    --self.temporaries_live;
  }

  [[nodiscard]] bool current() const {
    return rmm::mr::get_current_device_resource_ref() ==
           rmm::device_async_resource_ref{*resource};
  }

  // libcudf's pinned resource is the application's, wrapped in the backend's
  // pageable fallback by context creation, and its threshold is the
  // application's, raised as expected_pinned_threshold states.
  void check_process_pinned(char const* where) {
    auto const* fallback = cugeo::geometry::cudf::detail::installed_process_pinned_host_fallback();
    CHECK(fallback != nullptr && cugeo::geometry::cudf::detail::pinned_host_staging_state().wrapped,
          "[%s] libcudf's pinned resource is not the backend's fallback", where);
    CHECK(fallback->upstream() == rmm::host_device_async_resource_ref{*pinned},
          "[%s] the fallback does not wrap the application's pinned resource", where);
    CHECK(::cudf::get_allocate_host_as_pinned_threshold() == expected_pinned_threshold(),
          "[%s] pinned threshold %zu, expected %zu", where,
          ::cudf::get_allocate_host_as_pinned_threshold(), expected_pinned_threshold());
    ++process_checks;
  }

  Allocators& make_allocators() {
    std::lock_guard lock{mutex};
    static bool const registered = [] {
      auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_TEST_REGISTERED_HOST");
      return value != nullptr && std::string_view{value} == "1";
    }();
    auto& made = allocators.emplace_back(pool, registered);
    made.device_callbacks = made.device.callbacks();
    made.host_callbacks = made.host.callbacks();
    return made;
  }
};

Application* application();

// Checks a context's charges against its allocators' own tracking.
void sample(cugeo_geometry_cudf_context* context, Allocators& allocators, char const* where) {
  auto& app = *application();
  auto device = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  CHECK(cugeo_geometry_cudf_context_get_device_memory(context, &device, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "[%s] device memory %s", where, diag.message);
  CHECK(device.libcudf_temporaries_routed == 0, "[%s] temporaries routed past the application",
        where);
  CHECK(device.used_bytes == allocators.device.live.load(), "[%s] used %llu, allocator holds %llu",
        where, static_cast<unsigned long long>(device.used_bytes),
        static_cast<unsigned long long>(allocators.device.live.load()));
  // Without refusals every charge is an allocation the allocator made.
  CHECK(allocators.device.refusals.load() != 0 || device.peak_bytes == allocators.device.peak.load(),
        "[%s] peak %llu, allocator high-water %llu", where,
        static_cast<unsigned long long>(device.peak_bytes),
        static_cast<unsigned long long>(allocators.device.peak.load()));
  if (device.used_bytes != 0) ++app.device_samples;
  auto host = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_memory_info);
  diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  CHECK(cugeo_geometry_cudf_context_get_host_memory(context, &host, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "[%s] host memory %s", where, diag.message);
  CHECK(host.libcudf_staging_routed == 1, "[%s] libcudf staging not routed", where);
  CHECK(host.used_bytes == allocators.host.live.load() &&
            host.peak_bytes == allocators.host.peak.load(),
        "[%s] host used %llu peak %llu, allocator holds %llu high-water %llu", where,
        static_cast<unsigned long long>(host.used_bytes),
        static_cast<unsigned long long>(host.peak_bytes),
        static_cast<unsigned long long>(allocators.host.live.load()),
        static_cast<unsigned long long>(allocators.host.peak.load()));
  // Host blocks are lent and returned within a call, so between calls only
  // the peak is nonzero.
  if (host.peak_bytes != 0) ++app.host_samples;
}

// After a call: libcudf's pinned resource is the application's in the
// backend's fallback, and its threshold is the application's.
void after_call(char const* where) {
  if (auto* const app = application()) app->check_process_pinned(where);
}

// Samples every live context of the mode.
void sample(char const* where) {
  auto* const app = application();
  if (app == nullptr) return;
  app->check_process_pinned(where);
  std::lock_guard lock{app->mutex};
  for (auto const& [context, allocators] : app->live) sample(context, *allocators, where);
}

// Runs at exit, before the CUDA runtime's own exit handlers (registered
// earlier, when the resource was installed).
void finish() {
  auto& app = *application();
  std::lock_guard lock{app.mutex};
  std::uint64_t allocations = 0;
  std::uint64_t host_allocations = 0;
  std::uint64_t registered_allocations = 0;
  std::uint64_t host_peak = 0;
  for (auto& made : app.allocators) {
    CHECK(made.device.releases.load() == 1, "allocator release calls %d",
          made.device.releases.load());
    CHECK(made.device.live.load() == 0 && made.device.sizes.empty(),
          "allocator still holds %llu bytes",
          static_cast<unsigned long long>(made.device.live.load()));
    CHECK(made.host.releases.load() == 1, "host allocator release calls %d",
          made.host.releases.load());
    CHECK(made.host.live.load() == 0 && made.host.sizes.empty(),
          "host allocator still holds %llu bytes",
          static_cast<unsigned long long>(made.host.live.load()));
    allocations += made.device.allocations.load();
    host_allocations += made.host.allocations.load();
    if (made.host.registered) registered_allocations += made.host.allocations.load();
    host_peak = std::max(host_peak, made.host.peak.load());
  }
  CHECK(app.current(), "the application resource is no longer current");
  app.check_process_pinned("exit");
  CHECK(cugeo::geometry::cudf::detail::existing_device_pool(0) == nullptr,
        "a context made the process pool");
  CHECK(allocations != 0, "nothing allocated through the allocators");
  CHECK(app.device_samples.load() != 0, "no sample saw device bytes held");
#if !CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING
  CHECK(app.temporaries.load() != 0, "no libcudf temporary reached the application resource");
#endif
  CHECK(app.pinned_state.allocations.load() == 0,
        "%llu pinned allocations reached the application's process resource",
        static_cast<unsigned long long>(app.pinned_state.allocations.load()));
#ifdef CUGEO_GEOMETRY_CUDF_TEST_PINNED_CENSUS
  CHECK(foreign_pins.load() == app.pins_before, "%llu cudaHostAlloc calls outside the allocators",
        static_cast<unsigned long long>(foreign_pins.load() - app.pins_before));
#endif
  if (std::getenv("CUGEO_GEOMETRY_CUDF_TEST_REQUIRE_BOOLEAN_EXPORT") != nullptr) {
    CHECK(app.boolean_exports.load() != 0, "no BOOLEAN device export compared");
  }
  if (std::getenv("CUGEO_GEOMETRY_CUDF_TEST_REQUIRE_HOST_STAGING") != nullptr) {
    CHECK(host_allocations != 0 && app.host_samples.load() != 0,
          "no host block lent, or no sample saw a host peak");
  }
  if (std::getenv("CUGEO_GEOMETRY_CUDF_TEST_REGISTERED_HOST") != nullptr) {
    CHECK(registered_allocations == host_allocations, "a host block was not registered");
  }
  std::printf("application resource: %zu contexts, %llu allocator allocations, %llu libcudf "
              "temporaries (%lld live at exit), %llu nonzero device samples, %llu host blocks "
              "(%llu registered, high-water %llu bytes), %llu nonzero host peak samples, %llu BOOLEAN device exports "
              "compared, %llu process pinned resource checks\n",
              app.allocators.size(), static_cast<unsigned long long>(allocations),
              static_cast<unsigned long long>(app.temporaries.load()),
              static_cast<long long>(app.temporaries_live.load()),
              static_cast<unsigned long long>(app.device_samples.load()),
              static_cast<unsigned long long>(host_allocations),
              static_cast<unsigned long long>(registered_allocations),
              static_cast<unsigned long long>(host_peak),
              static_cast<unsigned long long>(app.host_samples.load()),
              static_cast<unsigned long long>(app.boolean_exports.load()),
              static_cast<unsigned long long>(app.process_checks.load()));
  std::fflush(stdout);
}

// The installed application, or null outside the mode. Never destroyed:
// libcudf may hold blocks of the current resources until the process ends.
Application* application() {
  static Application* const installed = []() -> Application* {
    auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_TEST_APPLICATION_RESOURCE");
    if (value == nullptr || std::string_view{value} != "1") return nullptr;
    cuda_check(cuInit(0));
    auto* app = new Application{};
    CUmemPoolProps props{};
    props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    props.location.id = 0;
    cuda_check(cuMemPoolCreate(&app->pool, &props));
    cuuint64_t keep = UINT64_MAX;
    cuda_check(cuMemPoolSetAttribute(app->pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &keep));
    app->resource = std::make_unique<rmm::mr::callback_memory_resource>(
        Application::allocate, Application::deallocate, app, app);
    static_cast<void>(rmm::mr::set_current_device_resource(
        ::cuda::mr::any_resource<::cuda::mr::device_accessible>{*app->resource}));
    app->pinned = std::make_unique<ProcessPinned>(app->pinned_state);
    static_cast<void>(::cudf::set_pinned_memory_resource(*app->pinned));
    ::cudf::set_allocate_host_as_pinned_threshold(kPinnedThreshold);
    app->pins_before = foreign_pins.load();
    CHECK(std::atexit(finish) == 0, "register the application resource check");
    std::printf("application resource current, a device and a host allocator per context\n");
    return app;
  }();
  return installed;
}

}

cugeo_geometry_cudf_diagnostic diagnostic() { return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); }

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

cugeo_geometry_cudf_identity next_identity() {
  static std::atomic<std::uint64_t> counter{0x5100};
  auto const value = counter.fetch_add(2) + 2;
  return {value, value + 1};
}


class CurrentContext final {
 public:
  explicit CurrentContext(CUcontext context) { cuda_check(cuCtxPushCurrent(context)); }
  CurrentContext(CurrentContext const&) = delete;
  CurrentContext& operator=(CurrentContext const&) = delete;
  ~CurrentContext() {
    CUcontext popped{};
    cuda_check(cuCtxPopCurrent(&popped));
  }
};

// The context's row envelope and device budgets. The defaults are the small
// envelope the oracle tests exercise, under a 64 MiB process pinned-host
// envelope the SDK cursors (point metric paging) reserve host staging from;
// it is an accounting budget, nothing is pinned by it. Timing probes pass
// larger ones.
struct ContextResources final : cugeo::geometry::cudf::test::NativeContextResources {
  ContextResources() {
    maximum_rows = 1024;
    input_device_bytes = 32 * kMiB;
    spatial_device_bytes = 128 * kMiB;
    relational_device_bytes = 64 * kMiB;
    export_device_bytes = 16 * kMiB;
    composite_device_bytes = 240 * kMiB + 16;
    pinned_host_bytes = 64 * kMiB;
  }
};

struct Context final {
  explicit Context(ContextResources const& resources = {}) {
    int64_text_mode();
    router_coverage::state();
    auto* const app = application_resource::application();
    if (app != nullptr && resources.device_allocator == nullptr &&
        resources.host_allocator == nullptr) {
      application = &app->make_allocators();
    }
    cugeo::geometry::cudf::test::NativeContextResources effective = resources;
    if (application != nullptr) {
      effective.device_allocator = &application->device_callbacks;
      effective.host_allocator = &application->host_callbacks;
    }
    value = cugeo::geometry::cudf::test::create_native_context(effective, &backend);
    info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_context_get_info(value, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "context info");
    diag = diagnostic();
    CHECK(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(value, &spatial, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "borrow spatial %s", diag.message);
    CHECK(spatial != nullptr, "spatial context");
    CHECK(app == nullptr || app->current(), "context create replaced the application resource");
    if (app != nullptr) app->check_process_pinned("context create");
    if (application != nullptr) {
      std::lock_guard lock{app->mutex};
      app->live.emplace(value, application);
    }
  }
  Context(Context const&) = delete;
  Context& operator=(Context const&) = delete;
  ~Context() {
    if (application != nullptr) {
      auto* const app = application_resource::application();
      std::lock_guard lock{app->mutex};
      application_resource::sample(value, *application, "context release");
      app->live.erase(value);
    }
    cugeo_geometry_cudf_context_release(value);
    application_resource::after_call("context release");
  }

  CUcontext cuda() const { return reinterpret_cast<CUcontext>(info.cuda_context); }

  std::uint64_t spatial_owned_bytes() const {
    cugeo_geometry_cuda_memory_info memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);
    cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    CHECK(cugeo_geometry_cuda_context_get_memory_info(spatial, &memory, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          "spatial memory info");
    return memory.owned_device_bytes;
  }

  cugeo_geometry_cudf_context* value{};
  cugeo_geometry_cudf_context_info info{};
  cugeo_geometry_cudf_digest256 backend{};
  cugeo_geometry_cuda_context* spatial{};
  // The context's allocators in the application resource mode.
  application_resource::Allocators* application{};
};

class DeviceBytes final {
 public:
  DeviceBytes(CUcontext context, void const* source, std::size_t size)
      : context_(context) {
    CurrentContext current(context_);
    cuda_check(cuMemAlloc(&pointer_, std::max<std::size_t>(size, 8)));
    if (size != 0) cuda_check(cuMemcpyHtoD(pointer_, source, size));
    cuda_check(cuCtxSynchronize());
  }
  DeviceBytes(DeviceBytes const&) = delete;
  DeviceBytes& operator=(DeviceBytes const&) = delete;
  ~DeviceBytes() {
    CurrentContext current(context_);
    cuda_check(cuMemFree(pointer_));
  }
  template <typename T>
  T const* get() const noexcept {
    return reinterpret_cast<T const*>(static_cast<std::uintptr_t>(pointer_));
  }

 private:
  CUcontext context_{};
  CUdeviceptr pointer_{};
};


std::optional<std::vector<std::uint8_t>> unhex(char const* text) {
  if (text == nullptr) return std::nullopt;
  std::vector<std::uint8_t> out;
  auto const digit = [](char c) -> std::uint8_t {
    return static_cast<std::uint8_t>(c <= '9' ? c - '0' : c - 'a' + 10);
  };
  for (std::size_t i = 0; text[i] != '\0'; i += 2) {
    out.push_back(static_cast<std::uint8_t>((digit(text[i]) << 4u) | digit(text[i + 1])));
  }
  return out;
}

// Little-endian WKB Point ordinate (0 = X, 1 = Y).
[[maybe_unused]] std::optional<double> wkb_point_ordinate(char const* text, int ordinate) {
  auto const wkb = unhex(text);
  if (!wkb.has_value()) return std::nullopt;
  CHECK(wkb->size() == 21, "point wkb size");
  double value{};
  std::memcpy(&value, wkb->data() + 5 + 8 * ordinate, sizeof(value));
  if (std::isnan(value)) return std::nullopt;  // EMPTY
  return value;
}

struct Decoded final {
  cugeo_geometry_cuda_geometry* geometry{};
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  cugeo_geometry_cudf_identity version{};
  bool native_bridge{};
};

// With `refused` set, a failed decode is returned (no geometry) with its
// status and message rather than failing the test. `declared_families`
// (CUGEO_GEOMETRY_CUDA_FAMILY_* bits, 0 for none) is the column's declared family mask: it
// lays out a decode with no present row, as a file source's schema does.
// With `rejections`, uses the native admit-rejected bridge; the caller releases
// the returned rejection owner after the table import copies the marks.
Decoded decode_wkb(Context const& context, std::vector<char const*> const& hex_rows,
                   std::uint32_t kind, std::int32_t srid = 0,
                   std::pair<cugeo_geometry_cuda_status, std::string>* refused = nullptr,
                   std::uint32_t declared_families = 0,
                   cugeo_geometry_cudf_decode_rejections* rejections = nullptr,
                   cugeo_geometry_cuda_srid_mode srid_mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM,
                   std::uint32_t decode_flags = 0) {
  std::vector<std::uint8_t> payload;
  std::vector<std::int32_t> offsets{0};
  std::vector<std::uint8_t> validity((hex_rows.size() + 7) / 8 + 1, 0);
  bool any_null = false;
  for (std::size_t row = 0; row < hex_rows.size(); ++row) {
    auto const wkb = unhex(hex_rows[row]);
    if (wkb.has_value()) {
      payload.insert(payload.end(), wkb->begin(), wkb->end());
      validity[row / 8] = static_cast<std::uint8_t>(validity[row / 8] | (1u << (row % 8)));
    } else {
      any_null = true;
    }
    offsets.push_back(static_cast<std::int32_t>(payload.size()));
  }
  DeviceBytes payload_device(context.cuda(), payload.data(), payload.size());
  DeviceBytes offsets_device(context.cuda(), offsets.data(),
                             offsets.size() * sizeof(std::int32_t));
  DeviceBytes validity_device(context.cuda(), validity.data(), validity.size());
  CUstream stream{};
  {
    CurrentContext current(context.cuda());
    cuda_check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  }
  Decoded result;
  result.version = next_identity();
  cugeo_geometry_cuda_cuda_wkb_column_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
  desc.kind = kind;
  desc.declared_family_mask = declared_families;
  // The stages under test evaluate planar XY only.
  desc.flags = CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY | decode_flags;
  desc.rows = hex_rows.size();
  desc.payload_bytes = payload.size();
  desc.payload = payload_device.get<std::uint8_t>();
  desc.offsets = offsets_device.get<std::int32_t>();
  desc.offsets_bytes = offsets.size() * sizeof(std::int32_t);
  if (any_null) {
    desc.validity = validity_device.get<std::uint8_t>();
    desc.validity_bytes = validity.size();
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
  } else {
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;
  }
  desc.identity.hi = result.version.hi;
  desc.identity.lo = result.version.lo;
  desc.identity.assurance_hi = result.version.hi;
  desc.identity.assurance_lo = result.version.lo;
  desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  desc.identity.srid = srid;
  desc.identity.srid_mode = srid_mode;
  desc.cuda_context = context.cuda();
  desc.producer_stream = stream;
  desc.device_ordinal = context.info.device_ordinal;
  if (rejections != nullptr) {
    void* geometry{};
    auto diag = diagnostic();
    auto const status = cugeo_geometry_cudf_context_decode_wkb_device(
        context.value, &desc, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, rejections, &geometry,
        &result.info, &diag);
    CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS && geometry != nullptr, "decode rejected WKB %d %s",
          status, diag.message);
    result.geometry = static_cast<cugeo_geometry_cuda_geometry*>(geometry);
    result.native_bridge = true;
    CurrentContext current(context.cuda());
    cuda_check(cuStreamDestroy(stream));
    return result;
  }
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto const status =
      cugeo_geometry_cuda_geometry_decode_wkb_device(context.spatial, &desc, &result.geometry, &stats, &diag);
  if (refused != nullptr && status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    *refused = {status, diag.message};
    CurrentContext current(context.cuda());
    cuda_check(cuStreamDestroy(stream));
    return result;
  }
  CHECK(status == CUGEO_GEOMETRY_CUDA_SUCCESS && result.geometry != nullptr, "decode wkb %d %s", status,
        diag.message);
  result.info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  CHECK(cugeo_geometry_cuda_geometry_get_info(context.spatial, result.geometry, &result.info, &diag) ==
            CUGEO_GEOMETRY_CUDA_SUCCESS,
        "geometry info %s", diag.message);
  {
    CurrentContext current(context.cuda());
    cuda_check(cuStreamDestroy(stream));
  }
  return result;
}

void release_geometry_owner(void* state) {
  cugeo_geometry_cuda_geometry_release(static_cast<cugeo_geometry_cuda_geometry*>(state));
}

}

#ifdef CUGEO_GEOMETRY_CUDF_TEST_PINNED_CENSUS
// Counts the cugeo-geometry-cuda child's own pinned allocations (see
// application_resource::foreign_pins).
extern "C" __attribute__((visibility("default"))) cudaError_t cudaHostAlloc(void** pointer,
                                                                     size_t bytes,
                                                                     unsigned int flags) {
  using Function = cudaError_t (*)(void**, size_t, unsigned int);
  static auto const next = cugeo::geometry::cuda::test_support::next_symbol<Function>("cudaHostAlloc");
  ++application_resource::foreign_pins;
  return next(pointer, bytes, flags);
}
#endif
