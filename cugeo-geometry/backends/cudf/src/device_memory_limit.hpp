// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Charge live allocations once and exclude pool reserves. The child
// allocation callback skips reclaimer retries because object release also
// takes the child context lock.
// Available-memory samples expire when device ownership changes.

#include "device_memory_pool.hpp"
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

namespace cugeo::geometry::cudf::detail {

// The reading of the current CUDA context's device's free memory that
// read_device_free_bytes takes: the SDK's cugeo_geometry_cuda_device_free_memory_get.
using DeviceFreeReader = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_device_free_memory*, cugeo_geometry_cuda_diagnostic*);

// Stores in free_bytes the current device's free bytes that size work: the
// allocatable_bytes of reader's reading (cugeo_geometry_cuda_device_free_memory_get: the
// driver's free figure, or on an integrated device the larger of that and the
// bytes /proc/meminfo leaves allocatable), at most device_free_cap when that
// test hook is set. Returns reader's failure, or CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR for a
// malformed cap, leaving free_bytes unchanged; a reading of 0 is a success.
[[nodiscard]] cugeo_geometry_cuda_status read_device_free_bytes(
    std::uint64_t& free_bytes, DeviceFreeReader reader = cugeo_geometry_cuda_device_free_memory_get) noexcept;
// The test hook CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES (contracts/device-memory.md),
// read on every call: a decimal byte count that caps every
// read_device_free_bytes reading (cugeo-geometry-cudf admission and
// cugeo_geometry_cudf_device_free_get), or nullopt when the variable is unset. A value that
// is empty or not a decimal count of at most 2^64 - 1 throws StatusError
// CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT naming the variable.
[[nodiscard]] std::optional<std::uint64_t> device_free_cap();
// read_device_free_bytes. Throws device_free_cap's StatusError for a malformed
// cap, and otherwise StatusError of the reading's class (map_spatial_status:
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED for CUGEO_GEOMETRY_CUDA_CAPACITY) when the device cannot report them.
[[nodiscard]] std::uint64_t device_free_bytes(DeviceFreeReader reader = cugeo_geometry_cuda_device_free_memory_get);
// The test hook CUGEO_GEOMETRY_CUDF_TEST_DEVICE_INTEGRATED (contracts/device-memory.md),
// read on every call: "1" reports every device as integrated, so its
// contexts take integrated_device_limit; unset, false. Any other value throws
// StatusError CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT naming the variable.
[[nodiscard]] bool device_integrated_override();
// The device memory limit of a context on an integrated device, whose memory
// is the host's: the allocatable bytes of reader's reading of the current
// device (at most device_free_cap) less host_memory_reserve (spill_store.hpp)
// of the device's total memory, at least
// CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES; and `requested` (0: none) when it
// is smaller. Counts as a read_device_free_bytes query. Throws what
// device_free_bytes throws.
[[nodiscard]] std::uint64_t integrated_device_limit(
    std::uint64_t requested, DeviceFreeReader reader = cugeo_geometry_cuda_device_free_memory_get);
// The read_device_free_bytes queries made so far by the process.
[[nodiscard]] std::uint64_t device_free_queries() noexcept;
// Makes every context's next available_bytes() query the device again
// (see DeviceMemoryLimit::available_bytes).
void invalidate_device_free_samples() noexcept;

class DeviceMemoryLimit;

// A live allocation made through a limit's upstream: its base address and
// the bytes requested.
struct OwnedAllocation final {
  std::uintptr_t base{};
  std::uint64_t bytes{};
};

// The RMM resource charging one DeviceMemoryLimit. Copies share the limit.
class LimitedDeviceResource final {
 public:
  RMM_CONSTEXPR_FRIEND void get_property(LimitedDeviceResource const&,
                                         ::cuda::mr::device_accessible) noexcept {}
  friend bool operator==(LimitedDeviceResource const& left,
                         LimitedDeviceResource const& right) noexcept {
    return left.state_ == right.state_;
  }
  friend bool operator!=(LimitedDeviceResource const& left,
                         LimitedDeviceResource const& right) noexcept {
    return !(left == right);
  }

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment);
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept;
  void* allocate_sync(std::size_t bytes, std::size_t alignment);
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept;

  struct State;

 private:
  friend class DeviceMemoryLimit;

  explicit LimitedDeviceResource(std::shared_ptr<State> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<State> state_;
};

static_assert(::cuda::mr::resource_with<LimitedDeviceResource, ::cuda::mr::device_accessible>);

class DeviceMemoryLimit final {
 public:
  // limit_bytes 0: no limit; the bytes are still counted. growth_bound
  // (0: none), on an integrated device: the bytes the context may hold
  // beyond those its upstream's reserve lends it (the pool's reserve, or what
  // `upstream_reserve` reports). A lent byte is charged once: an allocation
  // that would take the bytes in use past growth_bound + the bytes lent
  // borrows that excess from the reserve, read then, less what this
  // context's charges lent since; one the reserve cannot cover, or past
  // limit_bytes, fails as past any limit. For sizing, the limit in force is
  // min(limit_bytes, growth_bound + bytes lent + the reserve the last reading
  // found).
  DeviceMemoryLimit(DevicePool const& pool, std::uint64_t limit_bytes,
                    std::uint64_t growth_bound = 0);
  // Without a pool: every allocation goes to `upstream`, nothing is
  // reserved, and live allocations are recorded. `upstream_reserve`, when
  // set, returns the bytes `upstream` can still lend from memory it holds and
  // has not lent (an application pool's free reserve); it is read on every
  // available_bytes() call and, with a growth_bound, by every allocation that
  // borrows, outside every lock of this context; a throw counts as 0.
  // Unset: the upstream holds nothing beyond what it lent.
  DeviceMemoryLimit(::cuda::mr::any_resource<::cuda::mr::device_accessible> upstream,
                    std::uint64_t limit_bytes,
                    std::function<std::uint64_t()> upstream_reserve = {},
                    std::uint64_t growth_bound = 0);

  // Before the context is published: the application's reclaimer. Throws
  // StatusError: CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT for another struct size, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, and CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT without
  // reclaim.
  void reclaim_through(cugeo_geometry_cudf_device_reclaimer const& reclaimer);
  // The armed reclaimer is released with the last reference to the limit state.
  void arm_reclaimer() noexcept;
  // Before the context is published: the stream and CUDA context its
  // synchronous allocations use (see LimitedDeviceResource::State).
  void bind_sync_stream(CUcontext context, CUstream stream) noexcept;
  // Before the context is published: libcudf temporaries of calls on the
  // context route here when the router is device_ordinal's current resource,
  // which it is now (`routed`) or not.
  void route_temporaries_of(std::int32_t device_ordinal, bool routed) noexcept;
  // The device whose temporaries route here, or -1.
  [[nodiscard]] std::int32_t routed_device() const noexcept;
  // Whether every call so far found the router current (false when the
  // context routes nothing).
  [[nodiscard]] bool temporaries_routed() const noexcept;

  [[nodiscard]] LimitedDeviceResource resource() const noexcept {
    return LimitedDeviceResource{state_};
  }
  // cugeo_geometry_cuda_context_options.owned_device_limit, _state and _release for the
  // cugeo-geometry-cuda child: the child reports its owned bytes through it on
  // every change, so they count toward the limit and the peak. The state
  // shares the limit, so the child's objects may outlive this; the child
  // frees it through _release, and the caller frees it when the child's
  // creation fails.
  using ChildState = std::unique_ptr<std::shared_ptr<LimitedDeviceResource::State>>;
  [[nodiscard]] ChildState child_state() const;
  static std::uint64_t spatial_owned_limit(void* state, std::uint64_t owned_bytes) noexcept;
  static void spatial_release(void* state) noexcept;

  [[nodiscard]] bool limited() const noexcept;
  // 0 when unlimited; with a growth_bound, min(limit_bytes, growth_bound).
  [[nodiscard]] std::uint64_t limit_bytes() const noexcept;
  // RMM bytes live plus the child's owned bytes.
  [[nodiscard]] std::uint64_t used_bytes() const noexcept;
  // The most used_bytes() observed at any allocation of either allocator.
  [[nodiscard]] std::uint64_t peak_bytes() const noexcept;
  // Device bytes the context may still allocate:
  // min(limit in force - used, device free + reserve) + reclaimable, the
  // limit in force being limit_bytes or, with a growth_bound, as the
  // constructor states, from the reserve this call reads. Unlimited: device
  // free + reserve + reclaimable. The reserve is the device pool's, or what
  // `upstream_reserve` reports, and is otherwise 0; reclaimable is what the
  // armed reclaimer reports (counted in used, absent from device free).
  // The device's free bytes are a sample, queried again only after
  // invalidate_device_free_samples(): at the start of each execution, on
  // every allocation, free or failure of a context whose upstream is not the
  // device's pool, whenever a cugeo-geometry-cuda child's owned bytes change, and
  // when an allocation of any context fails; and at least every 100 ms (see
  // LimitedDeviceResource::State::sample_lifetime). Between those, the
  // pool's own accounting is authoritative for the rest: its growth since
  // the sample came out of the device's free bytes, and its trims went back
  // to them, so the sample moves by the change in the pool's reserved bytes.
  // A fresh sample reads the pool's reserved bytes on both sides of the
  // device's free bytes and is kept only when the two agree, so a trim or
  // growth during it is not counted twice; when no sample settles within
  // a few readings, the smallest room read is used and nothing is kept.
  // Memory taken outside every context's accounting (other processes,
  // allocations on threads outside a call) is seen at the next sample; work
  // that finds less than the sample promised fails its allocation, and the
  // failure invalidates the sample. Throws what device_free_bytes throws.
  [[nodiscard]] std::uint64_t available_bytes() const;
  // The live allocation, made through the upstream by the context or its
  // cugeo-geometry-cuda child, that holds [address, address + bytes); none with a
  // pool upstream, which records nothing. Throws only std::system_error from
  // the record's lock.
  [[nodiscard]] std::optional<OwnedAllocation> owned_allocation(std::uintptr_t address,
                                                                std::uint64_t bytes) const;
  // The upstream pool, or null.
  [[nodiscard]] DevicePool const* pool() const noexcept;
  // Returns the pool's reserve to the device (for work that allocates
  // outside it), and the bytes returned; 0 without a pool.
  std::uint64_t release_reserve() const noexcept;
  // The release at a context's destruction, under the process's idle reserve
  // policy (device_memory_pool.hpp); 0 without a pool.
  std::uint64_t release_idle_reserve() const noexcept;

  [[nodiscard]] std::shared_ptr<LimitedDeviceResource::State> const& state() const noexcept {
    return state_;
  }

 private:
  std::shared_ptr<LimitedDeviceResource::State> state_;
};

}
