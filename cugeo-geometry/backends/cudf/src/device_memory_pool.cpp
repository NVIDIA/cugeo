// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device_memory_pool.hpp"

#include "process_identity.hpp"

#include <cuda/devices>
#include <cuda/memory_pool>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

CUresult create_pool(CUmemoryPool* output, int device_ordinal) {
  try {
    // A device-local pool whose release threshold is unbounded and whose
    // maximum size is the device's memory: a maximum size of 0 takes the
    // driver's system-dependent default, which can be below the device's
    // memory, so the pool would refuse allocations the free memory that
    // sized the work could hold.
    ::cuda::device_ref const device{device_ordinal};
    ::cuda::memory_pool_properties properties{};
    properties.max_pool_size = ::cuda::device_attributes::total_global_memory(device);
    ::cuda::device_memory_pool pool{device, properties};
    *output = pool.release();
    return CUDA_SUCCESS;
  } catch (...) {
    return CUDA_ERROR_NOT_SUPPORTED;
  }
}

CUresult trim_pool(CUmemoryPool pool, std::size_t keep_bytes) {
  try {
    ::cuda::device_memory_pool_ref{pool}.trim_to(keep_bytes);
    return CUDA_SUCCESS;
  } catch (...) {
    return CUDA_ERROR_UNKNOWN;
  }
}

CUresult pool_usage(CUmemoryPool pool, std::uint64_t* reserved, std::uint64_t* used) {
  try {
    ::cuda::device_memory_pool_ref const ref{pool};
    *reserved = ref.attribute(::cuda::memory_pool_attributes::reserved_mem_current);
    *used = ref.attribute(::cuda::memory_pool_attributes::used_mem_current);
    return CUDA_SUCCESS;
  } catch (...) {
    return CUDA_ERROR_UNKNOWN;
  }
}

// The driver API, not CCCL's pool allocate: the reservation reports the
// refused allocation's CUresult, which CCCL's runtime error code does not
// carry.
CUresult grow_pool(CUmemoryPool pool, CUstream stream, std::size_t bytes, bool* allocated) {
  *allocated = false;
  CUdeviceptr pointer{};
  if (auto const status = cuMemAllocFromPoolAsync(&pointer, bytes, pool, stream);
      status != CUDA_SUCCESS) {
    return status;
  }
  *allocated = true;
  if (auto const status = cuMemFreeAsync(pointer, stream); status != CUDA_SUCCESS) return status;
  return cuStreamSynchronize(stream);
}

DevicePoolOps const kRealDevicePoolOps{create_pool, trim_pool, pool_usage, grow_pool};

std::atomic<IdleReservePolicy> idle_policy{IdleReservePolicy::release};

struct Pools final {
  std::mutex mutex;
  std::map<int, std::unique_ptr<DevicePool>> by_device;
};

// Leaked: pools outlive every context, and frees may reach them during
// static destruction.
Pools& pools() {
  static auto* const value = new Pools;
  return *value;
}

std::atomic<std::int64_t> idle_interval_ms{kIdleReleaseInterval.count()};

// The idle release's state. Leaked like the pools: the library thread is
// never joined, and holds may end during static destruction.
struct IdleRelease final {
  std::mutex mutex;
  // Notified when a hold ends, a release ends or the process exits: the
  // library thread waits for an arming or its deadline, a hold's
  // construction and the exit for a release in flight to end.
  std::condition_variable changed;
  // Invariant, under the mutex: releasing implies holds == 0. A release
  // starts only with no hold alive, and a hold is counted only once no
  // release is in flight, so no release runs while a hold lives.
  std::uint64_t holds{};
  bool releasing{};
  // An execution ended since the last hold was constructed. With no hold
  // alive the release is armed and due at deadline.
  bool pending{};
  std::chrono::steady_clock::time_point deadline{};
  // The registered streams. One is removed only while no release is in
  // flight, so the snapshot a release takes stays valid until it ends.
  std::vector<std::pair<CUstream, StreamSynchronize>> streams;
  // Set at process exit; no release starts after it.
  bool stopped{};
  bool thread_started{};
  std::uint64_t releases{};
  std::uint64_t waited{};
};

IdleRelease& idle_release() {
  static auto* const value = new IdleRelease;
  return *value;
}

// The process that started the library thread. A process forked from it has
// no such thread and may hold the mutex as the fork found it, so its exit
// leaves the state alone.
std::atomic<std::uint64_t> idle_thread_process{0};

// Under the release policy, every pool's reserve, once every stream in
// `streams` is synchronized; under retain, nothing, and no stream is
// synchronized. The driver's pool calls need no current context. Pools are
// never destroyed, so the pointers stay valid after the pools' lock is
// released.
void release_every_idle_reserve(
    std::vector<std::pair<CUstream, StreamSynchronize>> const& streams) noexcept {
  if (idle_reserve_policy() == IdleReservePolicy::retain) return;
  for (auto const& [stream, synchronize] : streams) static_cast<void>(synchronize(stream));
  std::vector<DevicePool const*> all;
  try {
    auto& registry = pools();
    std::lock_guard lock{registry.mutex};
    all.reserve(registry.by_device.size());
    for (auto const& [ordinal, pool] : registry.by_device) all.push_back(pool.get());
  } catch (...) {
    return;
  }
  for (auto const* pool : all) static_cast<void>(pool->release_idle_reserve());
}

// Runs the armed release with `lock` held on entry and on return; the
// driver calls run outside it.
void release_now(IdleRelease& idle, std::unique_lock<std::mutex>& lock) {
  std::vector<std::pair<CUstream, StreamSynchronize>> streams;
  try {
    streams = idle.streams;
  } catch (...) {
    // Without the snapshot the trims still return the observed blocks.
  }
  idle.pending = false;
  idle.releasing = true;
  lock.unlock();
  release_every_idle_reserve(streams);
  lock.lock();
  idle.releasing = false;
  ++idle.releases;
  idle.changed.notify_all();
}

void run_idle_releases() noexcept {
  try {
    auto& idle = idle_release();
    std::unique_lock lock{idle.mutex};
    while (!idle.stopped) {
      if (idle.holds != 0 || !idle.pending) {
        idle.changed.wait(lock);
      } else if (std::chrono::steady_clock::now() < idle.deadline) {
        idle.changed.wait_until(lock, idle.deadline);
      } else {
        release_now(idle, lock);
      }
    }
  } catch (...) {
  }
}

// Registered after the CUDA runtime's own exit handlers, since the first
// arming follows an execution, so it runs before them: it lets a release in
// flight finish, bounded by its synchronization of the registered streams and
// one trim per pool, and starts none after it.
struct StopIdleReleasesAtExit final {
  StopIdleReleasesAtExit() = default;
  StopIdleReleasesAtExit(StopIdleReleasesAtExit const&) = delete;
  StopIdleReleasesAtExit& operator=(StopIdleReleasesAtExit const&) = delete;
  ~StopIdleReleasesAtExit() {
    if (idle_thread_process.load(std::memory_order_acquire) != current_process_id()) return;
    try {
      auto& idle = idle_release();
      std::unique_lock lock{idle.mutex};
      idle.stopped = true;
      idle.changed.notify_all();
      idle.changed.wait(lock, [&] { return !idle.releasing; });
    } catch (...) {
    }
  }
};

bool start_idle_thread(IdleRelease& idle) noexcept {
  if (idle.thread_started) return true;
  try {
    std::thread{run_idle_releases}.detach();
  } catch (...) {
    return false;
  }
  idle.thread_started = true;
  idle_thread_process.store(current_process_id(), std::memory_order_release);
  static StopIdleReleasesAtExit const stop_at_exit;
  return true;
}

}

DevicePoolOps const& real_device_pool_ops() noexcept { return kRealDevicePoolOps; }

void set_idle_reserve_policy(IdleReservePolicy policy) noexcept {
  idle_policy.store(policy, std::memory_order_relaxed);
}

IdleReservePolicy idle_reserve_policy() noexcept {
  return idle_policy.load(std::memory_order_relaxed);
}

IdleReleaseHold::IdleReleaseHold(Work work) : work_(work) {
  auto& idle = idle_release();
  std::unique_lock lock{idle.mutex};
  if (idle.releasing) {
    ++idle.waited;
    idle.changed.wait(lock, [&] { return !idle.releasing; });
  }
  ++idle.holds;
  idle.pending = false;
}

IdleReleaseHold::~IdleReleaseHold() {
  auto& idle = idle_release();
  try {
    std::unique_lock lock{idle.mutex};
    --idle.holds;
    if (work_ == Work::execution) idle.pending = true;
    if (idle.holds != 0 || !idle.pending || idle.stopped) return;
    idle.deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds{idle_interval_ms.load(std::memory_order_relaxed)};
    if (start_idle_thread(idle)) {
      idle.changed.notify_all();
    } else {
      release_now(idle, lock);
    }
  } catch (...) {
  }
}

void add_idle_release_stream(CUstream stream, StreamSynchronize synchronize) {
  auto& idle = idle_release();
  std::lock_guard lock{idle.mutex};
  idle.streams.emplace_back(stream, synchronize);
}

void remove_idle_release_stream(CUstream stream) noexcept {
  auto& idle = idle_release();
  try {
    std::unique_lock lock{idle.mutex};
    idle.changed.wait(lock, [&] { return !idle.releasing; });
    std::erase_if(idle.streams, [&](auto const& entry) { return entry.first == stream; });
  } catch (...) {
  }
}

void set_idle_release_interval(std::chrono::milliseconds interval) noexcept {
  idle_interval_ms.store(interval.count(), std::memory_order_relaxed);
}

IdleReleaseCounts idle_release_counts() {
  auto& idle = idle_release();
  std::lock_guard lock{idle.mutex};
  return {idle.holds, idle.releases, idle.waited};
}

std::uint64_t DevicePool::reserve_bytes() const noexcept {
  std::uint64_t reserved{};
  std::uint64_t used{};
  if (!usage(reserved, used)) return 0;
  return reserved > used ? reserved - used : 0;
}

bool DevicePool::usage(std::uint64_t& reserved, std::uint64_t& used) const noexcept {
  return ops_->usage(handle_, &reserved, &used) == CUDA_SUCCESS;
}

std::uint64_t DevicePool::release_reserve(std::uint64_t bytes) const noexcept {
  std::uint64_t reserved{};
  std::uint64_t used{};
  if (bytes == 0 || ops_->usage(handle_, &reserved, &used) != CUDA_SUCCESS) return 0;
  auto const keep = reserved - std::min(reserved, bytes);
  if (ops_->trim_to(handle_, static_cast<std::size_t>(keep)) != CUDA_SUCCESS) return 0;
  std::uint64_t after{};
  if (ops_->usage(handle_, &after, &used) != CUDA_SUCCESS) return 0;
  return reserved > after ? reserved - after : 0;
}

std::uint64_t DevicePool::release_idle_reserve() const noexcept {
  return idle_reserve_policy() == IdleReservePolicy::retain ? 0 : release_reserve();
}

PoolGrowth DevicePool::grow(CUstream stream, std::uint64_t bytes) const noexcept {
  PoolGrowth result;
  std::uint64_t reserved{};
  std::uint64_t used{};
  if (auto const status = ops_->usage(handle_, &reserved, &used); status != CUDA_SUCCESS) {
    result.failure = status;
    return result;
  }
  result.reserve_before = reserved > used ? reserved - used : 0;
  bool allocated = false;
  auto const status = ops_->grow(handle_, stream, static_cast<std::size_t>(bytes), &allocated);
  if (!allocated) {
    result.allocation = status;
    // A refused allocation can leave the pool grown by what it mapped first.
    if (auto const trimmed = ops_->trim_to(handle_, static_cast<std::size_t>(reserved));
        trimmed != CUDA_SUCCESS) {
      result.failure = trimmed;
    }
  } else if (status != CUDA_SUCCESS) {
    result.failure = status;
  }
  if (auto const read = ops_->usage(handle_, &reserved, &used); read != CUDA_SUCCESS) {
    if (result.failure == CUDA_SUCCESS) result.failure = read;
  } else {
    result.reserve_after = reserved > used ? reserved - used : 0;
  }
  return result;
}

DevicePool const* existing_device_pool(int device_ordinal) {
  auto& all = pools();
  std::lock_guard lock{all.mutex};
  auto const found = all.by_device.find(device_ordinal);
  return found == all.by_device.end() ? nullptr : found->second.get();
}

DevicePool const* device_pool(int device_ordinal, DevicePoolOps const& ops) {
  auto& all = pools();
  std::lock_guard lock{all.mutex};
  auto& slot = all.by_device[device_ordinal];
  if (!slot) {
    CUmemoryPool handle{};
    if (ops.create(&handle, device_ordinal) != CUDA_SUCCESS || handle == nullptr) {
      all.by_device.erase(device_ordinal);
      return nullptr;
    }
    slot = std::make_unique<DevicePool>(handle, ops);
  }
  return slot.get();
}

}
