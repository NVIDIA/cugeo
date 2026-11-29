// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The available callback excludes pool reserves because the child reads them separately.

#include "device_memory_limit.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <memory>

namespace cugeo::geometry::cudf::detail {

class SpatialChildAllocator final {
 public:
  // Allocations through callbacks() are charged to `limit`.
  explicit SpatialChildAllocator(DeviceMemoryLimit const& limit);
  SpatialChildAllocator(SpatialChildAllocator const&) = delete;
  SpatialChildAllocator& operator=(SpatialChildAllocator const&) = delete;

  // Valid until the child calls release, or, when the child's creation
  // fails, until this object is destroyed.
  [[nodiscard]] cugeo_geometry_cuda_device_allocator const& callbacks() const noexcept { return callbacks_; }
  // After the child is created: its release frees the shared state.
  void hand_over() noexcept { static_cast<void>(state_.release()); }

  // cugeo_geometry_cuda_context_options.owned_device_limit and _release for this mode;
  // the state is DeviceMemoryLimit::child_state().
  static std::uint64_t owned_limit(void* state, std::uint64_t owned_bytes) noexcept;

 private:
  using Shared = std::shared_ptr<LimitedDeviceResource::State>;
  std::unique_ptr<Shared> state_;
  cugeo_geometry_cuda_device_allocator callbacks_{};
};

}
