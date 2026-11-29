// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "spatial_child_allocator.hpp"

#include "device_memory_limit_state.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <rmm/error.hpp>

#include <algorithm>
#include <new>
#include <optional>

namespace cugeo::geometry::cudf::detail {
namespace {

using Shared = std::shared_ptr<LimitedDeviceResource::State>;

constexpr std::uint64_t kGranule = CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES;

std::uint64_t granules(std::uint64_t bytes) noexcept {
  return (bytes + kGranule - 1) / kGranule * kGranule;
}

LimitedDeviceResource::State& state_of(void* opaque) noexcept {
  return **static_cast<Shared*>(opaque);
}

// Charges bytes to the limit as the child's, unless that passes it; the
// part the upstream's reserve lends, or nullopt.
std::optional<std::uint64_t> charge(LimitedDeviceResource::State& state,
                                    std::uint64_t bytes) noexcept {
  auto const lent = state.try_charge(bytes);
  if (lent) state.spatial_owned_bytes.fetch_add(bytes, std::memory_order_relaxed);
  return lent;
}

void uncharge(LimitedDeviceResource::State& state, std::uint64_t bytes) noexcept {
  state.spatial_owned_bytes.fetch_sub(bytes, std::memory_order_relaxed);
  state.used_bytes.fetch_sub(bytes, std::memory_order_relaxed);
}

cugeo_geometry_cuda_status allocate(void* opaque, std::uint64_t bytes, std::uint64_t alignment,
                      CUstream stream, void** out) {
  auto& state = state_of(opaque);
  auto const charged = granules(bytes);
  auto const lent = charge(state, charged);
  if (!lent) return CUGEO_GEOMETRY_CUDA_CAPACITY;
  void* pointer = nullptr;
  auto const failed = [&](cugeo_geometry_cuda_status status) {
    // A failed record returns the device memory it could not record.
    state.unwind_allocation(::cuda::stream_ref{stream}, pointer, bytes, alignment, *lent);
    uncharge(state, charged);
    return status;
  };
  try {
    pointer = state.allocate_upstream(::cuda::stream_ref{stream}, bytes, alignment);
    state.record(pointer, bytes);
    state.record_lent(pointer, *lent);
    state.upstream_changed();
    *out = pointer;
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
  } catch (rmm::out_of_memory const&) {
    // Including the device pool's exhaustion (allocate_upstream).
    return failed(CUGEO_GEOMETRY_CUDA_CAPACITY);
  } catch (rmm::bad_alloc const&) {
    // RMM reports CUDA errors other than out-of-memory as bad_alloc.
    return failed(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
  } catch (std::bad_alloc const&) {
    return failed(CUGEO_GEOMETRY_CUDA_CAPACITY);
  } catch (...) {
    return failed(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
  }
}

void deallocate(void* opaque, void* pointer, std::uint64_t bytes, std::uint64_t alignment,
                CUstream stream) {
  auto& state = state_of(opaque);
  state.deallocate_upstream(::cuda::stream_ref{stream}, pointer, bytes, alignment);
  state.upstream_changed();
  uncharge(state, granules(bytes));
}

std::int32_t owns(void* opaque, void const* pointer, std::uint64_t bytes) {
  try {
    return state_of(opaque).owner(reinterpret_cast<std::uintptr_t>(pointer), bytes).has_value()
               ? 1
               : 0;
  } catch (...) {
    return 0;
  }
}

std::uint64_t available(void* opaque) { return state_of(opaque).upstream_reserve_bytes(); }

void release(void* opaque) { delete static_cast<Shared*>(opaque); }

}

SpatialChildAllocator::SpatialChildAllocator(DeviceMemoryLimit const& limit)
    : state_(std::make_unique<Shared>(limit.state())) {
  callbacks_.struct_size = sizeof(callbacks_);
  callbacks_.user_data = state_.get();
  callbacks_.allocate = allocate;
  callbacks_.deallocate = deallocate;
  callbacks_.release = release;
  callbacks_.owns = owns;
  callbacks_.available = available;
}

std::uint64_t SpatialChildAllocator::owned_limit(void* opaque,
                                                 std::uint64_t owned_bytes) noexcept {
  // The child's held bytes are charged as it allocates; owned_bytes is the
  // part it keeps beyond a call, so the rest is transient scratch.
  auto& state = state_of(opaque);
  auto const used = state.used();
  auto const held = state.spatial_owned_bytes.load(std::memory_order_relaxed);
  auto const kept = std::min(owned_bytes, held);
  auto const others = used > kept ? used - kept : 0;
  // The child sizes its work from this room, a free-memory reading.
  state.read_reserve();
  auto const in_force = state.limit_in_force();
  return in_force > others ? in_force - others : 0;
}

}
