// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Pool allocations have a null CU_POINTER_ATTRIBUTE_CONTEXT; admission must
// recognize CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE instead.

#include <cuda.h>

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// What the process does with every pool's reserve once it is idle and when a
// context is destroyed (cugeo_geometry_cudf_device_reserve_policy_set). Process-wide, like
// the pools; the idle release and a context's destruction read it when they
// run.
enum class IdleReservePolicy : std::uint32_t { release, retain };
void set_idle_reserve_policy(IdleReservePolicy policy) noexcept;
[[nodiscard]] IdleReservePolicy idle_reserve_policy() noexcept;

// Private injection surface for the pool's driver calls.
struct DevicePoolOps final {
  CUresult (*create)(CUmemoryPool*, int device_ordinal);
  CUresult (*trim_to)(CUmemoryPool, std::size_t keep_bytes);
  // Reserved bytes and bytes in use by allocations.
  CUresult (*usage)(CUmemoryPool, std::uint64_t* reserved, std::uint64_t* used);
  // Allocates `bytes` from the pool on `stream`, frees them there and
  // synchronizes the stream; returns the first failure. `*allocated` is
  // whether the allocation succeeded, so a failure with it set is the
  // free's or the synchronization's.
  CUresult (*grow)(CUmemoryPool, CUstream stream, std::size_t bytes, bool* allocated);
};

// What DevicePool::grow did. The reserves are the pool's reserve before and
// after the call, as reserve_bytes() reads it; 0 where that reading failed.
struct PoolGrowth final {
  std::uint64_t reserve_before{};
  std::uint64_t reserve_after{};
  // The allocation's result; CUDA_SUCCESS when the pool served it.
  CUresult allocation{CUDA_SUCCESS};
  // The first failure of the usage reading before the allocation, the free,
  // the synchronization, the trim back or the usage reading after;
  // CUDA_SUCCESS without one.
  CUresult failure{CUDA_SUCCESS};
};

[[nodiscard]] DevicePoolOps const& real_device_pool_ops() noexcept;

class DevicePool final {
 public:
  DevicePool(CUmemoryPool handle, DevicePoolOps const& ops) noexcept
      : handle_(handle), ops_(&ops) {}

  [[nodiscard]] CUmemoryPool handle() const noexcept { return handle_; }
  // Free bytes the pool holds for reuse (0 when the driver cannot say).
  [[nodiscard]] std::uint64_t reserve_bytes() const noexcept;
  // The bytes the pool holds on the device and the bytes its allocations
  // use, or false when the driver cannot say.
  [[nodiscard]] bool usage(std::uint64_t& reserved, std::uint64_t& used) const noexcept;
  // Returns up to `bytes` of the reserve to the device (all of it when it
  // holds less), and the bytes returned. Blocks whose frees are still in
  // flight on a stream stay.
  std::uint64_t release_reserve(std::uint64_t bytes) const noexcept;
  std::uint64_t release_reserve() const noexcept { return release_reserve(UINT64_MAX); }
  // The release once the process is idle or at a context's destruction: all
  // of the reserve under the release policy, none under the retain policy.
  std::uint64_t release_idle_reserve() const noexcept;
  // Grows the reserve to at least `bytes` (DevicePoolOps::grow). When the
  // allocation fails, trims the pool back to the bytes it held before, so a
  // refused growth keeps none of what it took. Nothing runs when the usage
  // reading before it fails; the reading after it runs whatever came before.
  // Needs the pool's device's context current.
  [[nodiscard]] PoolGrowth grow(CUstream stream, std::uint64_t bytes) const noexcept;

 private:
  CUmemoryPool handle_{};
  DevicePoolOps const* ops_{};
};

// The pool for device_ordinal, made through `ops` on the first call for that
// device (later calls return it whatever their ops), or null when the
// device has no stream-ordered pools: contexts then allocate without one.
[[nodiscard]] DevicePool const* device_pool(int device_ordinal, DevicePoolOps const& ops);
// The pool for device_ordinal if a context has made it, else null.
[[nodiscard]] DevicePool const* existing_device_pool(int device_ordinal);

// How long the process runs no execution on a context that allocates from a
// pool before the idle release returns
// every pool's reserve.
inline constexpr std::chrono::milliseconds kIdleReleaseInterval{1000};

// Work that holds off the idle release while it lives. Constructing one
// waits for an idle release in flight to finish, so the work finds the
// reserve as the release leaves it, and cancels a pending one. An
// execution's end makes the release pending; once no hold is alive and one
// is pending, the release is armed and runs kIdleReleaseInterval later
// unless a hold is constructed first. A reservation's hold cancels a pending
// release without making one, so its reserve waits for the next execution.
// The release runs on one library thread, started at the first arming and
// never joined: at process exit it finishes a release in flight and runs no
// other, and it never waits out an interval. Where that thread cannot be
// started, the arming releases on the calling thread instead.
class IdleReleaseHold final {
 public:
  enum class Work : std::uint8_t { execution, reservation };
  // Throws std::system_error from the release's lock.
  explicit IdleReleaseHold(Work work);
  ~IdleReleaseHold();
  IdleReleaseHold(IdleReleaseHold const&) = delete;
  IdleReleaseHold& operator=(IdleReleaseHold const&) = delete;

 private:
  Work work_;
};

// The streams the process's contexts free pool memory on, each with the call
// that synchronizes it. The trim cannot return a block whose stream-ordered
// free the host has not observed, so the idle release synchronizes every
// registered stream before it trims: blocks freed on one since the last
// execution ended, a released result's among them, return too. A failed
// synchronization leaves that stream's blocks in the reserve.
using StreamSynchronize = CUresult (*)(CUstream);
// Throws std::bad_alloc and std::system_error.
void add_idle_release_stream(CUstream stream, StreamSynchronize synchronize);
// Waits for a release in flight to end, so the stream outlives every use the
// release makes of it.
void remove_idle_release_stream(CUstream stream) noexcept;

// Test hooks. The interval the next arming uses (kIdleReleaseInterval until
// set), and what the idle release has done.
void set_idle_release_interval(std::chrono::milliseconds interval) noexcept;
struct IdleReleaseCounts final {
  // Holds alive now.
  std::uint64_t holds{};
  // Idle releases run, on the library thread or the arming one.
  std::uint64_t releases{};
  // Holds whose construction waited for a release in flight.
  std::uint64_t waited{};
};
[[nodiscard]] IdleReleaseCounts idle_release_counts();

}
