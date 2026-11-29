// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The allocator's release callback runs after the last resource copy and
// allocation retire, unless context creation fails.

#include "cugeo/geometry/cudf/api.h"

#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail {

class DeviceAllocatorResource final {
 public:
  // Throws StatusError: CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT for another struct size, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, and CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT for another
  // kind or a missing allocate or deallocate.
  explicit DeviceAllocatorResource(cugeo_geometry_cudf_allocator const& allocator);

  RMM_CONSTEXPR_FRIEND void get_property(DeviceAllocatorResource const&,
                                         ::cuda::mr::device_accessible) noexcept {}
  friend bool operator==(DeviceAllocatorResource const& left,
                         DeviceAllocatorResource const& right) noexcept {
    return left.callbacks_ == right.callbacks_;
  }
  friend bool operator!=(DeviceAllocatorResource const& left,
                         DeviceAllocatorResource const& right) noexcept {
    return !(left == right);
  }

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment);
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept;
  // On the legacy default stream, synchronized. The limit's own synchronous
  // calls use its context's stream instead (LimitedDeviceResource::State).
  void* allocate_sync(std::size_t bytes, std::size_t alignment);
  // Returns the block after the device is synchronized; when that fails the
  // block is kept and the allocator is never released.
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept;

  // What the allocator reports it can still lend from memory it holds
  // (cugeo_geometry_cudf_allocator.available); 0 without the callback or on its failure.
  [[nodiscard]] std::uint64_t reserve_bytes() const noexcept;

  // Once armed, destruction of the last copy invokes allocator.release.
  void arm_release() const noexcept { callbacks_->armed.store(true, std::memory_order_release); }

 private:
  struct Callbacks final {
    explicit Callbacks(cugeo_geometry_cudf_allocator const& value) noexcept : allocator(value) {}
    Callbacks(Callbacks const&) = delete;
    Callbacks& operator=(Callbacks const&) = delete;
    ~Callbacks();

    cugeo_geometry_cudf_allocator const allocator;
    std::atomic<bool> armed{false};
  };
  std::shared_ptr<Callbacks> callbacks_;
};

static_assert(::cuda::mr::resource_with<DeviceAllocatorResource, ::cuda::mr::device_accessible>);

}
