// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The process's device pool (device_memory_pool.hpp), on device 0.

#include "device_memory_pool.hpp"
#include "support/refused_pool_growth.hpp"

#include <cuda.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <tuple>
#include <utility>

namespace {

constexpr int kSkipped = 77;
constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;

void require(bool condition, char const* what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL %s\n", what);
    std::exit(1);
  }
}

void require_cu(CUresult status, char const* what) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "FAIL %s: CUresult %d\n", what, static_cast<int>(status));
    std::exit(1);
  }
}

std::uint64_t reserved_bytes(CUmemoryPool pool) {
  std::uint64_t value{};
  require_cu(cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &value),
             "read the pool's reserved bytes");
  return value;
}

void grows_and_trims_back(cugeo::geometry::cudf::detail::DevicePool const& pool, CUstream stream) {
  using cugeo::geometry::cudf::detail::DevicePool;
  using cugeo::geometry::cudf::detail::DevicePoolOps;
  static_cast<void>(pool.release_reserve());
  auto const before = reserved_bytes(pool.handle());
  auto growth = pool.grow(stream, 256 * kMiB);
  require(growth.allocation == CUDA_SUCCESS && growth.failure == CUDA_SUCCESS,
          "a growth the device can serve succeeds");
  require(reserved_bytes(pool.handle()) >= before + 256 * kMiB,
          "the pool holds the bytes the growth asked for");
  require(growth.reserve_after >= 256 * kMiB, "the growth reports the reserve it left");

  // Empty, so the partial growth maps new memory rather than reusing the
  // reserve.
  static_cast<void>(pool.release_reserve());
  auto const emptied = reserved_bytes(pool.handle());
  DevicePoolOps refusing = cugeo::geometry::cudf::detail::real_device_pool_ops();
  refusing.grow = cugeo::geometry::cudf::test::refused_after_growing;
  DevicePool const refused_pool{pool.handle(), refusing};
  growth = refused_pool.grow(stream, 256 * kMiB);
  require(growth.allocation == CUDA_ERROR_OUT_OF_MEMORY && growth.failure == CUDA_SUCCESS,
          "a refused growth reports the allocation's CUresult");
  require(reserved_bytes(pool.handle()) == emptied,
          "a refused growth leaves the pool's reserved bytes as they were");
  static_cast<void>(pool.release_reserve());

  CUdeviceptr live{};
  require_cu(cuMemAllocFromPoolAsync(&live, 64 * kMiB, pool.handle(), stream),
             "a live allocation");
  growth = pool.grow(stream, 256 * kMiB);
  require(growth.allocation == CUDA_SUCCESS && growth.failure == CUDA_SUCCESS,
          "a reserve beside the live allocation");
  auto const held = reserved_bytes(pool.handle());
  growth = refused_pool.grow(stream, 512 * kMiB);
  require(growth.allocation == CUDA_ERROR_OUT_OF_MEMORY && growth.failure == CUDA_SUCCESS,
          "a refused growth beside a reserve and a live allocation reports the CUresult");
  require(reserved_bytes(pool.handle()) == held,
          "a refused growth keeps the held reserve and the live allocation's bytes");
  require(growth.reserve_after == growth.reserve_before,
          "a refused growth reports the reserve it found");
  require_cu(cuMemFreeAsync(live, stream), "free the live allocation");
  require_cu(cuStreamSynchronize(stream), "synchronize the live allocation's free");
  static_cast<void>(pool.release_reserve());
  std::puts("device memory pool: grows ahead of work, and a refused growth is trimmed back");
}

using cugeo::geometry::cudf::detail::IdleReleaseHold;
using cugeo::geometry::cudf::detail::idle_release_counts;
using cugeo::geometry::cudf::detail::set_idle_release_interval;
using namespace std::chrono_literals;

void end_an_execution() { IdleReleaseHold const execution{IdleReleaseHold::Work::execution}; }

// A registered stream the release synchronizes by counting the calls; it is
// never a real stream.
std::atomic<std::uint64_t> counted_synchronizes{0};
CUresult count_synchronize(CUstream) {
  ++counted_synchronizes;
  return CUDA_SUCCESS;
}
CUstream const kCountedStream = reinterpret_cast<CUstream>(std::uintptr_t{0x2000});

// Waits up to `limit` for `done`.
template <typename Done>
bool within(std::chrono::milliseconds limit, Done&& done) {
  auto const end = std::chrono::steady_clock::now() + limit;
  while (!done()) {
    if (std::chrono::steady_clock::now() >= end) return false;
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

std::uint64_t grow_reserve(cugeo::geometry::cudf::detail::DevicePool const& pool, CUstream stream) {
  auto const growth = pool.grow(stream, 256 * kMiB);
  require(growth.allocation == CUDA_SUCCESS && growth.failure == CUDA_SUCCESS,
          "a growth the device can serve succeeds");
  auto const reserved = reserved_bytes(pool.handle());
  require(reserved >= 256 * kMiB, "the pool holds the growth");
  return reserved;
}

void idle_release_follows_the_idle_edge(cugeo::geometry::cudf::detail::DevicePool const& pool,
                                        CUstream stream) {
  using cugeo::geometry::cudf::detail::IdleReservePolicy;
  using cugeo::geometry::cudf::detail::set_idle_reserve_policy;
  static_cast<void>(pool.release_reserve());

  // The interval passes with no hold alive: the whole reserve goes back.
  set_idle_release_interval(100ms);
  grow_reserve(pool, stream);
  auto releases = idle_release_counts().releases;
  end_an_execution();
  require(within(30s, [&] { return reserved_bytes(pool.handle()) == 0; }),
          "an idle process returns its whole reserve");
  // The count moves once the release has ended, after its trim.
  require(within(30s, [&] { return idle_release_counts().releases == releases + 1; }),
          "one idle release ran");

  // An execution that starts within the interval holds the reserve through
  // the interval's end, and its own end arms the release again.
  set_idle_release_interval(2s);
  auto const held = grow_reserve(pool, stream);
  releases = idle_release_counts().releases;
  end_an_execution();
  {
    IdleReleaseHold const next{IdleReleaseHold::Work::execution};
    std::this_thread::sleep_for(3s);
    require(reserved_bytes(pool.handle()) == held && idle_release_counts().releases == releases,
            "an execution started within the interval finds the reserve unreleased");
  }
  require(within(30s, [&] { return reserved_bytes(pool.handle()) == 0; }),
          "the later execution's end returns the reserve once the interval passes");

  // A reservation within the interval cancels the pending release and arms
  // none: its reserve waits for the next execution.
  grow_reserve(pool, stream);
  end_an_execution();
  { IdleReleaseHold const reservation{IdleReleaseHold::Work::reservation}; }
  auto const reserved = grow_reserve(pool, stream);
  releases = idle_release_counts().releases;
  std::this_thread::sleep_for(3s);
  require(reserved_bytes(pool.handle()) == reserved && idle_release_counts().releases == releases,
          "a reservation within the interval keeps the reserve for the next execution");
  set_idle_release_interval(100ms);
  end_an_execution();
  require(within(30s, [&] { return reserved_bytes(pool.handle()) == 0; }),
          "the next execution's end returns the reservation");

  // Under the retain policy the release runs, keeps the reserve and
  // synchronizes no stream, which it would only need for a trim; under the
  // release policy it synchronizes each registered stream. Each baseline is
  // read under a reservation hold, which waits for a release still in flight
  // (the previous step saw only its trim) and cancels a pending one, so the
  // next count is the release the following execution's end arms.
  auto const settled = [] {
    IdleReleaseHold const settle{IdleReleaseHold::Work::reservation};
    return std::pair{idle_release_counts().releases, counted_synchronizes.load()};
  };
  cugeo::geometry::cudf::detail::add_idle_release_stream(kCountedStream, count_synchronize);
  set_idle_reserve_policy(IdleReservePolicy::retain);
  auto const retained = grow_reserve(pool, stream);
  std::uint64_t synchronizes{};
  std::tie(releases, synchronizes) = settled();
  end_an_execution();
  require(within(30s, [&] { return idle_release_counts().releases == releases + 1; }),
          "the idle release runs under the retain policy");
  require(reserved_bytes(pool.handle()) == retained, "the retain policy keeps the reserve");
  require(counted_synchronizes == synchronizes,
          "the idle release under the retain policy synchronizes no stream");
  set_idle_reserve_policy(IdleReservePolicy::release);
  std::tie(releases, synchronizes) = settled();
  end_an_execution();
  require(within(30s, [&] { return idle_release_counts().releases == releases + 1; }),
          "the idle release runs under the release policy");
  require(counted_synchronizes == synchronizes + 1,
          "the idle release under the release policy synchronizes the registered stream");
  cugeo::geometry::cudf::detail::remove_idle_release_stream(kCountedStream);
  static_cast<void>(pool.release_reserve());
  std::puts("device memory pool: the idle release returns the reserve once the process is idle");
}

// A second pool, on an ordinal no device has, whose trim, while `blocking`
// is set, holds its release in flight until `gate` opens, reading the holds
// alive throughout; `gate` opens only from the test, after a hold has
// waited and the time it would take to enter has passed.
std::atomic<bool> blocking{false};
std::atomic<bool> trim_entered{false};
std::atomic<bool> gate{false};
std::atomic<std::uint64_t> most_holds_in_trim{0};
std::uint64_t waited_before{};
constexpr int kBlockingOrdinal = 4096;

CUresult blocking_create(CUmemoryPool* output, int) {
  *output = reinterpret_cast<CUmemoryPool>(std::uintptr_t{0x1000});
  return CUDA_SUCCESS;
}

void read_holds_in_trim() {
  auto const holds = idle_release_counts().holds;
  if (holds > most_holds_in_trim) most_holds_in_trim = holds;
}

CUresult blocking_trim(CUmemoryPool, std::size_t) {
  read_holds_in_trim();
  if (blocking.exchange(false)) {
    trim_entered = true;
    static_cast<void>(within(30s, [] {
      read_holds_in_trim();
      return gate.load();
    }));
    read_holds_in_trim();
  }
  return CUDA_SUCCESS;
}

CUresult blocking_usage(CUmemoryPool, std::uint64_t* reserved, std::uint64_t* used) {
  *reserved = 64;
  *used = 0;
  return CUDA_SUCCESS;
}

CUresult blocking_grow(CUmemoryPool, CUstream, std::size_t, bool* allocated) {
  *allocated = false;
  return CUDA_ERROR_NOT_SUPPORTED;
}

void a_hold_waits_for_a_release_in_flight() {
  static cugeo::geometry::cudf::detail::DevicePoolOps const ops{blocking_create, blocking_trim,
                                                       blocking_usage, blocking_grow};
  require(cugeo::geometry::cudf::detail::device_pool(kBlockingOrdinal, ops) != nullptr,
          "the blocking pool");
  set_idle_release_interval(0ms);
  waited_before = idle_release_counts().waited;
  auto const releases_before = idle_release_counts().releases;
  blocking = true;
  end_an_execution();
  require(within(30s, [] { return trim_entered.load(); }), "the release reaches the trim");
  std::atomic<bool> entered{false};
  std::atomic<std::uint64_t> releases_at_entry{0};
  std::thread execution{[&] {
    IdleReleaseHold const hold{IdleReleaseHold::Work::execution};
    releases_at_entry = idle_release_counts().releases;
    entered = true;
  }};
  require(within(30s, [] { return idle_release_counts().waited > waited_before; }),
          "the execution's start found the release in flight");
  std::this_thread::sleep_for(200ms);
  bool const entered_in_flight = entered;
  gate = true;
  execution.join();
  require(!entered_in_flight, "the execution did not start while the release was in flight");
  require(releases_at_entry > releases_before, "the execution started after the release ended");
  require(most_holds_in_trim == 0, "no hold was alive while the release ran");
  require(within(30s, [] { return idle_release_counts().holds == 0; }), "every hold ended");
  set_idle_release_interval(cugeo::geometry::cudf::detail::kIdleReleaseInterval);
  std::puts("device memory pool: an execution waits for a release in flight");
}

#if CUDA_VERSION >= 13020
constexpr int kMaxPoolSizeAttributeVersion = 13020;
#endif

int max_size_covers_the_device(cugeo::geometry::cudf::detail::DevicePool const& pool, CUdevice device) {
#if CUDA_VERSION >= 13020
  int driver_version{};
  require_cu(cuDriverGetVersion(&driver_version), "cuDriverGetVersion");
  if (driver_version < kMaxPoolSizeAttributeVersion) {
    std::printf("SKIP the driver supports CUDA %d; CU_MEMPOOL_ATTR_MAX_POOL_SIZE needs %d\n",
                driver_version, kMaxPoolSizeAttributeVersion);
    return kSkipped;
  }
  std::size_t total{};
  require_cu(cuDeviceTotalMem(&total, device), "cuDeviceTotalMem");
  std::uint64_t maximum{};
  require_cu(cuMemPoolGetAttribute(pool.handle(), CU_MEMPOOL_ATTR_MAX_POOL_SIZE, &maximum),
             "read the pool's maximum size");
  // 0 is the driver's default, whatever the device's memory.
  require(maximum >= total, "the pool's maximum size covers the device's total memory");
  std::puts("device memory pool: maximum size covers the device's memory");
  return 0;
#else
  static_cast<void>(pool);
  static_cast<void>(device);
  std::printf("SKIP built with CUDA %d; CU_MEMPOOL_ATTR_MAX_POOL_SIZE needs 13020\n", CUDA_VERSION);
  return kSkipped;
#endif
}

}

int main() {
  require_cu(cuInit(0), "cuInit");
  CUdevice device{};
  require_cu(cuDeviceGet(&device, 0), "cuDeviceGet");
  CUcontext context{};
  require_cu(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
  require_cu(cuCtxSetCurrent(context), "cuCtxSetCurrent");

  auto const* pool =
      cugeo::geometry::cudf::detail::device_pool(0, cugeo::geometry::cudf::detail::real_device_pool_ops());
  require(pool != nullptr, "device 0 has a stream-ordered pool");

  CUstream stream{};
  require_cu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
  CUdeviceptr pointer{};
  require_cu(cuMemAllocFromPoolAsync(&pointer, std::size_t{1} << 20, pool->handle(), stream),
             "allocate from the pool");
  require_cu(cuMemFreeAsync(pointer, stream), "free to the pool");
  require_cu(cuStreamSynchronize(stream), "cuStreamSynchronize");
  grows_and_trims_back(*pool, stream);
  idle_release_follows_the_idle_edge(*pool, stream);
  a_hold_waits_for_a_release_in_flight();
  require_cu(cuStreamDestroy(stream), "cuStreamDestroy");

  // Last, so a skip reports every other check as run.
  auto const status = max_size_covers_the_device(*pool, device);
  require_cu(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
  return status;
}
