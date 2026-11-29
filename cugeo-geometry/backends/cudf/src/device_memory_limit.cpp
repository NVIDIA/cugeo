// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device_memory_limit.hpp"

#include "device_memory_limit_state.hpp"
#include "cugeo/geometry/cudf/api.h"

#include "api_boundary.hpp"
#include "cuda_exhaustion.hpp"
#include "spatial_status.hpp"
#include "spill_store.hpp"

#include <rmm/error.hpp>

#include <cuda/memory_pool>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <system_error>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::size_t kGranule = CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES;

std::uint64_t granules(std::size_t bytes) noexcept {
  return (static_cast<std::uint64_t>(bytes) + kGranule - 1) / kGranule * kGranule;
}

// Makes a CUDA context current for a scope, when it is not already.
class ScopedCurrentContext final {
 public:
  explicit ScopedCurrentContext(CUcontext context) noexcept {
    CUcontext current{};
    if (context == nullptr || (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == context)) {
      return;
    }
    pushed_ = cuCtxPushCurrent(context) == CUDA_SUCCESS;
  }
  ScopedCurrentContext(ScopedCurrentContext const&) = delete;
  ScopedCurrentContext& operator=(ScopedCurrentContext const&) = delete;
  ~ScopedCurrentContext() {
    CUcontext popped{};
    if (pushed_) static_cast<void>(cuCtxPopCurrent(&popped));
  }

 private:
  bool pushed_{};
};

// Runs an upstream allocation. CCCL resources (the device pool's) report
// exhaustion as ::cuda::cuda_error; the spill and retry paths catch
// rmm::out_of_memory, as RMM's own resources throw it. Any other CUDA error
// (a sticky fault, an invalid value) propagates unchanged.
template <class Allocate>
void* exhaustion_as_out_of_memory(std::size_t bytes, Allocate&& allocate) {
  try {
    return allocate();
  } catch (std::bad_alloc const&) {
    throw;
  } catch (std::exception const& error) {
    if (!cuda_out_of_memory(error)) throw;
    throw rmm::out_of_memory{"device allocation of " + std::to_string(bytes) +
                             " bytes: " + error.what()};
  }
}

std::uint64_t saturating_add(std::uint64_t left, std::uint64_t right) noexcept {
  return right > std::numeric_limits<std::uint64_t>::max() - left
             ? std::numeric_limits<std::uint64_t>::max()
             : left + right;
}

// Advanced after every change to device ownership that a sample cannot
// derive (see DeviceMemoryLimit::available_bytes); process-wide, as the
// contexts of a device share its memory.
std::atomic<std::uint64_t> g_sample_epoch{0};
std::atomic<std::uint64_t> g_free_queries{0};

// Set while a reclaimer callback runs on this thread: what it allocates
// and what sizes work inside it see no reclaimer, so it never re-enters.
thread_local bool t_in_reclaimer = false;

class InReclaimer final {
 public:
  InReclaimer() noexcept { t_in_reclaimer = true; }
  InReclaimer(InReclaimer const&) = delete;
  InReclaimer& operator=(InReclaimer const&) = delete;
  ~InReclaimer() { t_in_reclaimer = false; }
};

}

cugeo_geometry_cuda_status read_device_free_bytes(std::uint64_t& free_bytes, DeviceFreeReader reader) noexcept {
  g_free_queries.fetch_add(1, std::memory_order_relaxed);
  cugeo_geometry_cuda_device_free_memory memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_free_memory);
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  if (auto const status = reader(&memory, &diagnostic); status != CUGEO_GEOMETRY_CUDA_SUCCESS) return status;
  std::optional<std::uint64_t> cap;
  try {
    cap = device_free_cap();
  } catch (...) {
    return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
  }
  free_bytes = cap ? std::min<std::uint64_t>(memory.allocatable_bytes, *cap)
                   : memory.allocatable_bytes;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

std::optional<std::uint64_t> device_free_cap() {
  constexpr char kVariable[] = "CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES";
  auto const* text = std::getenv(kVariable);
  if (text == nullptr) return std::nullopt;
  std::string_view const value{text};
  std::uint64_t cap{};
  auto const [end, error] = std::from_chars(value.data(), value.data() + value.size(), cap);
  if (value.empty() || error != std::errc{} || end != value.data() + value.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, std::string{kVariable} +
                                                  " must be a decimal byte count, not '" +
                                                  std::string{value} + "'");
  }
  return cap;
}

std::uint64_t device_free_bytes(DeviceFreeReader reader) {
  static_cast<void>(device_free_cap());
  std::uint64_t free_bytes{};
  require_spatial_status(read_device_free_bytes(free_bytes, reader), "device free memory");
  return free_bytes;
}

bool device_integrated_override() {
  constexpr char kVariable[] = "CUGEO_GEOMETRY_CUDF_TEST_DEVICE_INTEGRATED";
  auto const* text = std::getenv(kVariable);
  if (text == nullptr) return false;
  if (std::string_view{text} != "1") {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      std::string{kVariable} + " must be 1, not '" + text + "'");
  }
  return true;
}

std::uint64_t integrated_device_limit(std::uint64_t requested, DeviceFreeReader reader) {
  auto const cap = device_free_cap();
  g_free_queries.fetch_add(1, std::memory_order_relaxed);
  cugeo_geometry_cuda_device_free_memory memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_device_free_memory);
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  require_spatial_status(reader(&memory, &diagnostic), "device free memory");
  auto const allocatable =
      cap ? std::min<std::uint64_t>(memory.allocatable_bytes, *cap) : memory.allocatable_bytes;
  auto const reserve = host_memory_reserve(memory.driver_total_bytes);
  auto const bound = std::max<std::uint64_t>(allocatable > reserve ? allocatable - reserve : 0,
                                             CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES);
  return requested == 0 ? bound : std::min(requested, bound);
}

std::uint64_t device_free_queries() noexcept {
  return g_free_queries.load(std::memory_order_relaxed);
}

void invalidate_device_free_samples() noexcept {
  g_sample_epoch.fetch_add(1, std::memory_order_acq_rel);
}

std::uint64_t LimitedDeviceResource::State::upstream_reserve_bytes() const noexcept {
  if (!upstream_reserve) return 0;
  try {
    return upstream_reserve();
  } catch (...) {
    return 0;
  }
}

LimitedDeviceResource::State::~State() {
  if (reclaimer_armed.load(std::memory_order_acquire) && reclaimer.release != nullptr) {
    reclaimer.release(reclaimer.user_data);
  }
}

std::uint64_t LimitedDeviceResource::State::reclaim(std::uint64_t bytes) noexcept {
  if (t_in_reclaimer || !reclaimer_armed.load(std::memory_order_acquire)) return 0;
  std::uint64_t released{};
  {
    InReclaimer const inside;
    released = reclaimer.reclaim(reclaimer.user_data, bytes);
  }
  if (released != 0) invalidate_device_free_samples();
  return released;
}

std::uint64_t LimitedDeviceResource::State::reclaimable() const noexcept {
  if (t_in_reclaimer || !reclaimer_armed.load(std::memory_order_acquire) ||
      reclaimer.reclaimable == nullptr) {
    return 0;
  }
  InReclaimer const inside;
  return reclaimer.reclaimable(reclaimer.user_data);
}

std::uint64_t LimitedDeviceResource::State::device_room() {
  // Read outside the sample's lock: an application allocator's callback may
  // block on its own locks.
  auto const upstream_free = upstream_reserve_bytes();
  std::uint64_t pool_reserve{};
  auto const room = pooled_room(pool_reserve);
  note_reserve(saturating_add(pool_reserve, upstream_free));
  return saturating_add(room, upstream_free);
}

void LimitedDeviceResource::State::note_reserve(std::uint64_t reserve) noexcept {
  if (growth_bound == 0) return;
  std::lock_guard lock{lending_mutex};
  reserve_seen = reserve;
}

std::uint64_t LimitedDeviceResource::State::reserve_now() const noexcept {
  std::uint64_t reserve{};
  std::uint64_t reserved{};
  std::uint64_t pool_used{};
  if (pool != nullptr && pool->usage(reserved, pool_used)) {
    reserve = reserved > pool_used ? reserved - pool_used : 0;
  }
  return saturating_add(reserve, upstream_reserve_bytes());
}

void LimitedDeviceResource::State::read_reserve() noexcept {
  if (growth_bound == 0) return;
  note_reserve(reserve_now());
}

std::uint64_t LimitedDeviceResource::State::pooled_room(std::uint64_t& reserve) {
  reserve = 0;
  // Read before the sample: a change that lands after this read, but before
  // the sample, leaves the sample marked older than it is.
  auto const epoch = g_sample_epoch.load(std::memory_order_acquire);
  std::lock_guard lock{sample_mutex};
  std::uint64_t reserved{};
  std::uint64_t used{};
  // Without the pool's accounting nothing can be derived (and its reserve
  // reads as none).
  auto const unaccounted = [&](std::uint64_t free_bytes) {
    sample_valid = false;
    reserve = 0;
    return free_bytes;
  };
  if (pool != nullptr && !pool->usage(reserved, used)) return unaccounted(device_free_bytes());
  reserve = reserved > used ? reserved - used : 0;
  auto const now = std::chrono::steady_clock::now();
  if (sample_valid && sample_epoch == epoch && now - sample_time < sample_lifetime) {
    // The cached sample's two figures agree (see below), so the pool's
    // growth since came out of the device's free bytes and its trims went
    // back to them: held - reserved is the free figure now. This equals a
    // fresh reading only if nothing outside the accounting moved since the
    // sample; a trim that made room for such an allocation overstates by its
    // size until the next sample.
    auto const held = saturating_add(sample_free, sample_reserved);
    return saturating_add(held > reserved ? held - reserved : 0, reserve);
  }
  if (pool == nullptr) {
    auto const free_bytes = device_free_bytes();
    sample_valid = true;
    sample_epoch = epoch;
    sample_time = now;
    sample_free = free_bytes;
    sample_reserved = 0;
    return free_bytes;
  }
  // A trim moves bytes from the pool's reserved figure to the device's free
  // figure, and a growth moves them back, so the free figure is read between
  // two readings of the pool: a sample whose reserved readings agree saw
  // neither between them, and only such a sample is cached. Samples that do
  // not settle give the smallest room any of them read, counting the smaller
  // reserve, so an unsettled reading understates.
  std::optional<std::uint64_t> smallest;
  std::uint64_t smallest_reserve{};
  for (int sample = 0; sample < kRoomSamples; ++sample) {
    if (sample != 0) {
      if (!pool->usage(reserved, used)) return unaccounted(device_free_bytes());
      reserve = reserved > used ? reserved - used : 0;
    }
    auto const free_bytes = device_free_bytes();
    std::uint64_t reserved_after{};
    std::uint64_t used_after{};
    if (!pool->usage(reserved_after, used_after)) return unaccounted(free_bytes);
    auto const reserve_after = reserved_after > used_after ? reserved_after - used_after : 0;
    if (reserved_after == reserved) {
      sample_valid = true;
      sample_epoch = epoch;
      sample_time = now;
      sample_free = free_bytes;
      sample_reserved = reserved_after;
      reserve = reserve_after;
      return saturating_add(free_bytes, reserve);
    }
    auto const sample_reserve = std::min(reserve, reserve_after);
    auto const room = saturating_add(free_bytes, sample_reserve);
    if (!smallest || room < *smallest) {
      smallest = room;
      smallest_reserve = sample_reserve;
    }
  }
  sample_valid = false;
  reserve = smallest_reserve;
  return *smallest;
}

void LimitedDeviceResource::State::note_peak(std::uint64_t used) noexcept {
  auto peak = peak_bytes.load(std::memory_order_relaxed);
  while (used > peak &&
         !peak_bytes.compare_exchange_weak(peak, used, std::memory_order_relaxed)) {
  }
}

std::uint64_t LimitedDeviceResource::State::used() const noexcept {
  return used_bytes.load(std::memory_order_relaxed);
}

std::optional<std::uint64_t> LimitedDeviceResource::State::try_charge(
    std::uint64_t bytes) noexcept {
  if (growth_bound == 0) {
    auto used = used_bytes.load(std::memory_order_relaxed);
    do {
      if (bytes > limit || used > limit - bytes) return std::nullopt;
    } while (!used_bytes.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed));
    note_peak(used + bytes);
    return 0;
  }
  if (bytes > limit) return std::nullopt;
  // The bytes past growth_bound + lent_bytes the charge would take, or
  // nullopt when it passes the limit. The child's owned-bytes reports move
  // used_bytes without lending_mutex; each check reads one value and adds to
  // it, as theirs do.
  auto const past_bound = [&](std::uint64_t used) -> std::optional<std::uint64_t> {
    if (used > limit - bytes) return std::nullopt;
    auto const room = saturating_add(growth_bound, lent_bytes);
    return used + bytes > room ? used + bytes - room : 0;
  };
  std::uint64_t pending_seen{};
  std::uint64_t lent_seen{};
  {
    std::lock_guard lock{lending_mutex};
    auto const used = used_bytes.load(std::memory_order_relaxed);
    auto const past = past_bound(used);
    if (!past) return std::nullopt;
    if (*past == 0) {
      used_bytes.fetch_add(bytes, std::memory_order_relaxed);
      note_peak(used + bytes);
      return 0;
    }
    pending_seen = pending_lent;
    lent_seen = lent_total;
  }
  // Outside the lock: an application allocator's callback may block on its
  // own locks.
  auto const reserve = reserve_now();
  std::lock_guard lock{lending_mutex};
  // Lent since the snapshot, or pending at it: still in the reserve read, or
  // taken from it since; counted out either way.
  auto const claimed = saturating_add(pending_seen, lent_total - lent_seen);
  auto const lendable = reserve > claimed ? reserve - claimed : 0;
  auto const used = used_bytes.load(std::memory_order_relaxed);
  auto const lent = past_bound(used);
  if (!lent || *lent > bytes || *lent > lendable) return std::nullopt;
  used_bytes.fetch_add(bytes, std::memory_order_relaxed);
  lent_bytes += *lent;
  pending_lent += *lent;
  lent_total += *lent;
  reserve_seen = lendable - *lent;
  note_peak(used + bytes);
  return lent;
}

std::uint64_t LimitedDeviceResource::State::charge(std::uint64_t bytes) {
  auto const lent = try_charge(bytes);
  if (!lent) {
    throw rmm::out_of_memory{"device memory limit of " + std::to_string(limit_in_force()) +
                             " bytes reached: " + std::to_string(bytes) +
                             " bytes requested with " + std::to_string(used()) + " in use"};
  }
  rmm_live_bytes.fetch_add(bytes, std::memory_order_relaxed);
  return *lent;
}

std::uint64_t LimitedDeviceResource::State::limit_in_force() const noexcept {
  if (growth_bound == 0) return limit;
  std::lock_guard lock{lending_mutex};
  return std::min(limit,
                  saturating_add(growth_bound, saturating_add(lent_bytes, reserve_seen)));
}

void LimitedDeviceResource::State::return_lent(std::uint64_t lent) noexcept {
  if (lent == 0) return;
  std::lock_guard lock{lending_mutex};
  lent_bytes -= lent;
  pending_lent -= lent;
}

void LimitedDeviceResource::State::record_lent(void const* pointer, std::uint64_t lent) {
  if (lent == 0) return;
  std::lock_guard lock{lending_mutex};
  lent_allocations.insert_or_assign(reinterpret_cast<std::uintptr_t>(pointer), lent);
  pending_lent -= lent;
}

LimitedDeviceResource::State::Retired LimitedDeviceResource::State::retire(
    void const* pointer) noexcept {
  Retired retired;
  if (pointer == nullptr) return retired;
  auto const address = reinterpret_cast<std::uintptr_t>(pointer);
  if (records_allocations) {
    std::lock_guard lock{allocations_mutex};
    retired.allocation = allocations.extract(address);
  }
  if (growth_bound != 0) {
    std::lock_guard lock{lending_mutex};
    retired.lent = lent_allocations.extract(address);
  }
  return retired;
}

void LimitedDeviceResource::State::settle(Retired&& retired) noexcept {
  if (retired.lent.empty()) return;
  std::lock_guard lock{lending_mutex};
  lent_bytes -= retired.lent.mapped();
}

void LimitedDeviceResource::State::restore(Retired&& retired) noexcept {
  if (!retired.allocation.empty()) {
    std::lock_guard lock{allocations_mutex};
    allocations.insert(std::move(retired.allocation));
  }
  if (!retired.lent.empty()) {
    std::lock_guard lock{lending_mutex};
    lent_allocations.insert(std::move(retired.lent));
  }
}

void LimitedDeviceResource::State::uncharge_rmm(std::uint64_t bytes) noexcept {
  rmm_live_bytes.fetch_sub(bytes, std::memory_order_relaxed);
  used_bytes.fetch_sub(bytes, std::memory_order_relaxed);
}

void LimitedDeviceResource::State::record(void const* pointer, std::size_t bytes) {
  if (!records_allocations || pointer == nullptr) return;
  std::lock_guard lock{allocations_mutex};
  allocations.insert_or_assign(reinterpret_cast<std::uintptr_t>(pointer),
                               static_cast<std::uint64_t>(bytes));
}

std::optional<OwnedAllocation> LimitedDeviceResource::State::owner(std::uintptr_t address,
                                                                   std::uint64_t bytes) const {
  if (!records_allocations) return std::nullopt;
  std::lock_guard lock{allocations_mutex};
  auto found = allocations.upper_bound(address);
  if (found == allocations.begin()) return std::nullopt;
  --found;
  auto const offset = address - found->first;
  if (offset > found->second || bytes > found->second - offset) return std::nullopt;
  return OwnedAllocation{found->first, found->second};
}

void* LimitedDeviceResource::State::allocate(::cuda::stream_ref stream, std::size_t bytes,
                                             std::size_t alignment) {
  return reclaiming(bytes, [&] {
    auto const charged = granules(bytes);
    auto const lent = charge(charged);
    void* pointer = nullptr;
    try {
      pointer = allocate_upstream(stream, bytes, alignment);
      record(pointer, bytes);
      record_lent(pointer, lent);
      upstream_changed();
      return pointer;
    } catch (...) {
      unwind_allocation(stream, pointer, bytes, alignment, lent);
      uncharge_rmm(charged);
      throw;
    }
  });
}

void LimitedDeviceResource::State::deallocate(::cuda::stream_ref stream, void* pointer,
                                              std::size_t bytes,
                                              std::size_t alignment) noexcept {
  deallocate_upstream(stream, pointer, bytes, alignment);
  upstream_changed();
  uncharge_rmm(granules(bytes));
}

void LimitedDeviceResource::State::deallocate_upstream(::cuda::stream_ref stream, void* pointer,
                                                       std::size_t bytes,
                                                       std::size_t alignment) noexcept {
  settle(retire(pointer));
  rmm::device_async_resource_ref{upstream}.deallocate(stream, pointer, bytes, alignment);
}

void LimitedDeviceResource::State::unwind_allocation(::cuda::stream_ref stream, void* pointer,
                                                     std::size_t bytes, std::size_t alignment,
                                                     std::uint64_t lent) noexcept {
  if (pointer != nullptr) deallocate_upstream(stream, pointer, bytes, alignment);
  invalidate_device_free_samples();
  return_lent(lent);
}

void* LimitedDeviceResource::State::allocate_sync(std::size_t bytes, std::size_t alignment) {
  return reclaiming(bytes, [&] {
    auto const charged = granules(bytes);
    auto const lent = charge(charged);
    void* pointer = nullptr;
    try {
      pointer = allocate_on_sync_stream(bytes, alignment);
      record(pointer, bytes);
      record_lent(pointer, lent);
      upstream_changed();
      return pointer;
    } catch (...) {
      auto retired = retire(pointer);
      auto const returned =
          pointer == nullptr || deallocate_on_sync_stream(pointer, bytes, alignment);
      invalidate_device_free_samples();
      if (returned) {
        settle(std::move(retired));
        return_lent(lent);
        uncharge_rmm(charged);
      } else {
        restore(std::move(retired));
      }
      throw;
    }
  });
}

void LimitedDeviceResource::State::deallocate_sync(void* pointer, std::size_t bytes,
                                                   std::size_t alignment) noexcept {
  auto retired = retire(pointer);
  if (!deallocate_on_sync_stream(pointer, bytes, alignment)) {
    restore(std::move(retired));
    return;
  }
  settle(std::move(retired));
  upstream_changed();
  uncharge_rmm(granules(bytes));
}

void* LimitedDeviceResource::State::allocate_upstream(::cuda::stream_ref stream, std::size_t bytes,
                                                      std::size_t alignment) {
  return exhaustion_as_out_of_memory(bytes, [&] {
    return rmm::device_async_resource_ref{upstream}.allocate(stream, bytes, alignment);
  });
}

void* LimitedDeviceResource::State::allocate_on_sync_stream(std::size_t bytes,
                                                            std::size_t alignment) {
  rmm::device_async_resource_ref resource{upstream};
  if (sync_stream == nullptr) {
    return exhaustion_as_out_of_memory(bytes,
                                       [&] { return resource.allocate_sync(bytes, alignment); });
  }
  ScopedCurrentContext current{sync_context};
  ::cuda::stream_ref const stream{reinterpret_cast<cudaStream_t>(sync_stream)};
  auto* pointer = allocate_upstream(stream, bytes, alignment);
  if (auto const synced = cuStreamSynchronize(sync_stream); synced != CUDA_SUCCESS) {
    resource.deallocate(stream, pointer, bytes, alignment);
    if (cuda_out_of_memory(synced)) {
      throw rmm::out_of_memory{"synchronize a synchronous device allocation"};
    }
    // A device fault: reported as the pool's own synchronous path (the
    // unbound branch) reports it.
    throw ::cuda::cuda_error{static_cast<cudaError_t>(synced),
                           "synchronize a synchronous device allocation"};
  }
  return pointer;
}

bool LimitedDeviceResource::State::deallocate_on_sync_stream(void* pointer, std::size_t bytes,
                                                             std::size_t alignment) noexcept {
  rmm::device_async_resource_ref resource{upstream};
  if (sync_stream == nullptr) {
    resource.deallocate_sync(pointer, bytes, alignment);
    return true;
  }
  // As cudaFree: work queued on any stream of the context may still use it.
  ScopedCurrentContext current{sync_context};
  if (cuCtxSynchronize() != CUDA_SUCCESS) {
    try {
      static_cast<void>(new std::shared_ptr<State>(shared_from_this()));
    } catch (std::bad_weak_ptr const&) {
      // A State no shared_ptr owns has no other owner to outlive.
    }
    return false;
  }
  resource.deallocate(::cuda::stream_ref{reinterpret_cast<cudaStream_t>(sync_stream)}, pointer,
                      bytes, alignment);
  static_cast<void>(cuStreamSynchronize(sync_stream));
  return true;
}

void* LimitedDeviceResource::allocate(::cuda::stream_ref stream, std::size_t bytes,
                                      std::size_t alignment) {
  return state_->allocate(stream, bytes, alignment);
}

void LimitedDeviceResource::deallocate(::cuda::stream_ref stream, void* pointer,
                                       std::size_t bytes, std::size_t alignment) noexcept {
  state_->deallocate(stream, pointer, bytes, alignment);
}

void* LimitedDeviceResource::allocate_sync(std::size_t bytes, std::size_t alignment) {
  return state_->allocate_sync(bytes, alignment);
}

void LimitedDeviceResource::deallocate_sync(void* pointer, std::size_t bytes,
                                            std::size_t alignment) noexcept {
  state_->deallocate_sync(pointer, bytes, alignment);
}

DeviceMemoryLimit::DeviceMemoryLimit(DevicePool const& pool, std::uint64_t limit_bytes,
                                     std::uint64_t growth_bound)
    : state_(std::make_shared<LimitedDeviceResource::State>(
          ::cuda::mr::any_resource<::cuda::mr::device_accessible>{
              ::cuda::device_memory_pool_ref{pool.handle()}},
          limit_bytes, &pool, std::function<std::uint64_t()>{}, growth_bound)) {}

DeviceMemoryLimit::DeviceMemoryLimit(
    ::cuda::mr::any_resource<::cuda::mr::device_accessible> upstream, std::uint64_t limit_bytes,
    std::function<std::uint64_t()> upstream_reserve, std::uint64_t growth_bound)
    : state_(std::make_shared<LimitedDeviceResource::State>(
          std::move(upstream), limit_bytes, nullptr, std::move(upstream_reserve),
          growth_bound)) {}

DeviceMemoryLimit::ChildState DeviceMemoryLimit::child_state() const {
  return std::make_unique<std::shared_ptr<LimitedDeviceResource::State>>(state_);
}

void DeviceMemoryLimit::spatial_release(void* opaque) noexcept {
  delete static_cast<std::shared_ptr<LimitedDeviceResource::State>*>(opaque);
}

std::uint64_t DeviceMemoryLimit::spatial_owned_limit(void* opaque,
                                                     std::uint64_t owned_bytes) noexcept {
  auto& state = **static_cast<std::shared_ptr<LimitedDeviceResource::State>*>(opaque);
  auto const previous = state.spatial_owned_bytes.exchange(owned_bytes, std::memory_order_relaxed);
  // The child's bytes include allocations the device's pool does not see
  // (its own mapped pages), so the pool's accounting cannot derive them.
  if (owned_bytes != previous) invalidate_device_free_samples();
  // Modular: the word moves by owned_bytes - previous in either direction.
  auto const used =
      state.used_bytes.fetch_add(owned_bytes - previous, std::memory_order_relaxed) +
      (owned_bytes - previous);
  state.note_peak(used);
  auto const live = state.rmm_live_bytes.load(std::memory_order_relaxed);
  // The child sizes its work from this room, a free-memory reading.
  state.read_reserve();
  auto const in_force = state.limit_in_force();
  return in_force > live ? in_force - live : 0;
}

void DeviceMemoryLimit::reclaim_through(cugeo_geometry_cudf_device_reclaimer const& reclaimer) {
  if (reclaimer.struct_size != sizeof(cugeo_geometry_cudf_device_reclaimer)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "device reclaimer ABI");
  }
  for (auto const word : reclaimer.reserved) {
    if (word != 0) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "device reclaimer reserved field");
  }
  if (reclaimer.reclaim == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "device reclaimer callback");
  }
  state_->reclaimer = reclaimer;
}

void DeviceMemoryLimit::arm_reclaimer() noexcept {
  if (state_->reclaimer.reclaim != nullptr) {
    state_->reclaimer_armed.store(true, std::memory_order_release);
  }
}

void DeviceMemoryLimit::bind_sync_stream(CUcontext context, CUstream stream) noexcept {
  state_->sync_context = context;
  state_->sync_stream = stream;
}

void DeviceMemoryLimit::route_temporaries_of(std::int32_t device_ordinal, bool routed) noexcept {
  state_->routed_device = device_ordinal;
  state_->temporaries_routed.store(routed, std::memory_order_relaxed);
}

std::int32_t DeviceMemoryLimit::routed_device() const noexcept { return state_->routed_device; }

bool DeviceMemoryLimit::temporaries_routed() const noexcept {
  return state_->temporaries_routed.load(std::memory_order_relaxed);
}

bool DeviceMemoryLimit::limited() const noexcept { return state_->limited; }

std::uint64_t DeviceMemoryLimit::limit_bytes() const noexcept {
  if (!state_->limited) return 0;
  return state_->growth_bound != 0 ? std::min(state_->limit, state_->growth_bound)
                                   : state_->limit;
}

std::uint64_t DeviceMemoryLimit::used_bytes() const noexcept {
  return state_->used();
}

std::uint64_t DeviceMemoryLimit::peak_bytes() const noexcept {
  return state_->peak_bytes.load(std::memory_order_relaxed);
}

DevicePool const* DeviceMemoryLimit::pool() const noexcept { return state_->pool; }

std::optional<OwnedAllocation> DeviceMemoryLimit::owned_allocation(std::uintptr_t address,
                                                                   std::uint64_t bytes) const {
  return state_->owner(address, bytes);
}

std::uint64_t DeviceMemoryLimit::release_reserve() const noexcept {
  return state_->pool != nullptr ? state_->pool->release_reserve() : 0;
}

std::uint64_t DeviceMemoryLimit::release_idle_reserve() const noexcept {
  return state_->pool != nullptr ? state_->pool->release_idle_reserve() : 0;
}

std::uint64_t DeviceMemoryLimit::available_bytes() const {
  auto const free_bytes = state_->device_room();
  auto const reclaimable = state_->reclaimable();
  if (!state_->limited) return saturating_add(free_bytes, reclaimable);
  auto const used = state_->used();
  auto const in_force = state_->limit_in_force();
  return saturating_add(std::min(free_bytes, in_force > used ? in_force - used : 0),
                        reclaimable);
}

}
