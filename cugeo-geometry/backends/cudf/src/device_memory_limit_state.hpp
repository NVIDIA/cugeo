// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The shared state behind DeviceMemoryLimit and LimitedDeviceResource, also
// used by the router of libcudf temporaries (device_memory_router.cpp).

#include "device_memory_limit.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>

namespace cugeo::geometry::cudf::detail {

struct LimitedDeviceResource::State final
    : std::enable_shared_from_this<LimitedDeviceResource::State> {
  State(::cuda::mr::any_resource<::cuda::mr::device_accessible> resource, std::uint64_t bytes,
        DevicePool const* device_pool = nullptr,
        std::function<std::uint64_t()> reserve = {}, std::uint64_t bound = 0)
      : upstream(std::move(resource)),
        pool(device_pool),
        upstream_reserve(std::move(reserve)),
        records_allocations(device_pool == nullptr),
        limited(bytes != 0 || bound != 0),
        limit(bytes != 0 ? bytes : std::numeric_limits<std::uint64_t>::max()),
        growth_bound(bound) {}
  // Releases the reclaimer once it was armed.
  ~State();

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment);
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept;
  void* allocate_sync(std::size_t bytes, std::size_t alignment);
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept;

  // `upstream`'s allocation, with its exhaustion as rmm::out_of_memory (see
  // device_memory_limit.hpp); charges nothing.
  void* allocate_upstream(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment);
  // Returns `pointer`, which `upstream` allocated, to it on `stream`, its
  // records retired first: the upstream may hand the address to another
  // allocation at once. Uncharges nothing.
  void deallocate_upstream(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                           std::size_t alignment) noexcept;
  // Undoes a charge whose stream-ordered allocation failed or could not be
  // recorded: returns `pointer`, when set, as deallocate_upstream does,
  // invalidates the device's free samples and returns the charge's `lent`
  // bytes. The caller uncharges the bytes from its own count.
  void unwind_allocation(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                         std::size_t alignment, std::uint64_t lent) noexcept;

  // Synchronous calls (RMM's allocate_sync/deallocate_sync) run in order on
  // sync_stream when one is bound, as cudaMalloc/cudaFree would: an
  // upstream's own synchronous path may use a stream of another device.
  // deallocate_on_sync_stream returns the block only once the context is
  // synchronized; when that fails it keeps the block, and this state (so the
  // upstream and its allocator), for the process, and returns false.
  void* allocate_on_sync_stream(std::size_t bytes, std::size_t alignment);
  bool deallocate_on_sync_stream(void* pointer, std::size_t bytes, std::size_t alignment) noexcept;

  // With records_allocations: notes a live allocation `upstream` made
  // (throws when it cannot, leaving the allocation to the caller), and finds
  // the live allocation holding [address, address + bytes). Without, record
  // does nothing and owner finds none.
  void record(void const* pointer, std::size_t bytes);
  [[nodiscard]] std::optional<OwnedAllocation> owner(std::uintptr_t address,
                                                     std::uint64_t bytes) const;

  // A freed allocation's records (record, record_lent), out of their maps.
  struct Retired {
    std::map<std::uintptr_t, std::uint64_t>::node_type allocation;
    std::map<std::uintptr_t, std::uint64_t>::node_type lent;
  };
  // Takes the records of the allocation at `pointer` out, before the
  // upstream takes the block back: the upstream may hand the address to
  // another allocation at once, whose records a later removal would take.
  // settle, once the upstream took it, takes its lent bytes out of
  // lent_bytes; restore, when the upstream kept it, puts the records back
  // (reinserting a node allocates nothing).
  [[nodiscard]] Retired retire(void const* pointer) noexcept;
  void settle(Retired&& retired) noexcept;
  void restore(Retired&& retired) noexcept;

  // Charges bytes to used_bytes unless that passes the limit in force, and
  // returns the part of them the upstream's reserve lends (0 without a
  // growth_bound), or nullopt. With a growth_bound a charge lends only the
  // bytes that would take used_bytes past growth_bound + lent_bytes, and
  // only from the reserve read for it (reserve_now, outside every lock of
  // this context), less what this context's charges lent since the reading
  // could have seen them.
  [[nodiscard]] std::optional<std::uint64_t> try_charge(std::uint64_t bytes) noexcept;
  // try_charge's bytes to the RMM count, or throws rmm::out_of_memory;
  // returns the lent part.
  std::uint64_t charge(std::uint64_t bytes);
  void uncharge_rmm(std::uint64_t bytes) noexcept;
  // The bytes used_bytes may reach, for sizing: limit, and with a
  // growth_bound at most growth_bound + lent_bytes + reserve_seen.
  [[nodiscard]] std::uint64_t limit_in_force() const noexcept;
  // With a growth_bound: `lent` bytes of a charge whose allocation failed
  // leave lent_bytes; record_lent notes that the live allocation at
  // `pointer` holds a charge's `lent` bytes (throws when it cannot). Either
  // ends the charge's pending lending. Without one, each does nothing.
  void return_lent(std::uint64_t lent) noexcept;
  void record_lent(void const* pointer, std::uint64_t lent);
  void note_peak(std::uint64_t used) noexcept;
  [[nodiscard]] std::uint64_t used() const noexcept;
  // After an allocation or free through `upstream`: the device's free bytes
  // changed in a way the pool's accounting does not show unless upstream is
  // the pool.
  void upstream_changed() const noexcept {
    if (pool == nullptr) invalidate_device_free_samples();
  }
  // The device's free bytes plus the pool's reserve, or the upstream's
  // (see DeviceMemoryLimit::available_bytes). With a growth_bound, the
  // reserve it reads becomes reserve_seen.
  [[nodiscard]] std::uint64_t device_room();
  // The device's free bytes plus the process pool's reserve, sampled; the
  // reserve, read on every call, in `reserve` (0 without the pool's
  // accounting). A fresh sample reads the pool, the free bytes, then the
  // pool again, up to kRoomSamples times, until the two reserved readings
  // agree; only such a sample is cached, and without one the smallest room
  // read is returned.
  [[nodiscard]] std::uint64_t pooled_room(std::uint64_t& reserve);
  static constexpr int kRoomSamples = 4;
  // The pool's reserve plus what upstream_reserve reports, read now.
  [[nodiscard]] std::uint64_t reserve_now() const noexcept;
  // With a growth_bound: reserve_seen becomes `reserve` (note_reserve), or
  // reserve_now (read_reserve; outside every lock of this context).
  void note_reserve(std::uint64_t reserve) noexcept;
  void read_reserve() noexcept;
  // What upstream_reserve reports; 0 when unset or when it throws.
  [[nodiscard]] std::uint64_t upstream_reserve_bytes() const noexcept;

  // After an allocation of `bytes` was refused, by the limit or by the
  // upstream's exhaustion: the bytes the armed reclaimer released, 0 without
  // one or inside its own call on this thread (an allocation it makes is
  // not reclaimed for).
  [[nodiscard]] std::uint64_t reclaim(std::uint64_t bytes) noexcept;
  // What the armed reclaimer could release now; 0 without one or inside its
  // own call on this thread.
  [[nodiscard]] std::uint64_t reclaimable() const noexcept;
  // `allocate`'s result, retried after every rmm::out_of_memory that the
  // reclaimer relieves; the refusal propagates once it releases nothing.
  template <class Allocate>
  decltype(auto) reclaiming(std::uint64_t bytes, Allocate&& allocate) {
    for (;;) {
      try {
        return allocate();
      } catch (rmm::out_of_memory const&) {
        if (reclaim(bytes) == 0) throw;
      }
    }
  }

  ::cuda::mr::any_resource<::cuda::mr::device_accessible> upstream;
  // The pool `upstream` allocates from, or null.
  DevicePool const* const pool;
  // Without a pool: what `upstream` can still lend from memory it holds, or
  // empty when it cannot say.
  std::function<std::uint64_t()> const upstream_reserve;
  // Whether the live allocations through `upstream` (the context's and its
  // cugeo-geometry-cuda child's) are recorded: true without a pool, where the
  // driver cannot attribute them to the context by pool.
  bool const records_allocations;
  mutable std::mutex allocations_mutex;
  // Base address -> requested bytes of each live allocation.
  std::map<std::uintptr_t, std::uint64_t> allocations;
  bool const limited;
  std::uint64_t const limit;
  // On an integrated device: the bytes the context may hold beyond those
  // its upstream's reserve lends it, the integrated bound (0: none). A byte
  // the reserve lends is charged once, to used_bytes: the bound grows by it
  // while it is lent (lent_bytes).
  std::uint64_t const growth_bound;
  mutable std::mutex lending_mutex;
  std::uint64_t lent_bytes{};
  // Lent bytes of charges whose upstream allocation has not yet returned
  // (still in the reserve a reading finds), and every byte charges lent.
  std::uint64_t pending_lent{};
  std::uint64_t lent_total{};
  // The reserve the last reading found, less what charges lent from it
  // since: a sizing figure, which admits nothing.
  std::uint64_t reserve_seen{};
  // Base address -> lent bytes of each live allocation that holds some.
  std::map<std::uintptr_t, std::uint64_t> lent_allocations;
  // rmm_live_bytes + spatial_owned_bytes: the one word every charge against
  // the limit updates, so concurrent charges of either kind cannot pass it.
  std::atomic<std::uint64_t> used_bytes{0};
  std::atomic<std::uint64_t> rmm_live_bytes{0};
  // The cugeo-geometry-cuda child's bytes: as it reports them without a pool, or
  // as it allocates through the pool or application allocator.
  std::atomic<std::uint64_t> spatial_owned_bytes{0};
  std::atomic<std::uint64_t> peak_bytes{0};
  // Set once before the context is published.
  CUcontext sync_context{};
  CUstream sync_stream{};
  // The device whose libcudf temporaries route here, or -1.
  std::int32_t routed_device{-1};
  std::atomic<bool> temporaries_routed{false};
  // device_room's sample: the device's free bytes and the pool's reserved
  // bytes, read at invalidation epoch sample_epoch and at sample_time. It
  // is read again once sample_lifetime has passed, so memory other
  // processes take or return is seen within that long even while nothing
  // here changes.
  std::mutex sample_mutex;
  bool sample_valid{};
  std::uint64_t sample_epoch{};
  std::chrono::steady_clock::time_point sample_time{};
  std::chrono::steady_clock::duration sample_lifetime{std::chrono::milliseconds{100}};
  std::uint64_t sample_free{};
  std::uint64_t sample_reserved{};
  // The application's reclaimer (cugeo_geometry_cudf_context_desc.device_reclaimer), set
  // once before the context is published, and whether it is armed: called,
  // and released with this state, only from the context's publication on.
  cugeo_geometry_cudf_device_reclaimer reclaimer{};
  std::atomic<bool> reclaimer_armed{false};
};

}
