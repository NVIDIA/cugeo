// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Failed stream retirement keeps live storage and its allocator alive while
// queued device reads may still access it.

#include "api_boundary.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cuda/api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail {

// The check of a block a host allocator returned. status is CUGEO_GEOMETRY_CUDF_SUCCESS when
// the block is page-locked host memory (cudaHostAlloc, cuMemHostAlloc or
// cudaHostRegister) with a device address in the current CUDA context;
// CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED when the driver answers that it is not; and
// the class of a failed query (cuda_status.hpp: CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED for
// CUDA_ERROR_OUT_OF_MEMORY, else CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) otherwise. reason
// names which, and is null on success.
struct PinnedBlockCheck {
  cugeo_geometry_cudf_status status;
  char const* reason;
};
[[nodiscard]] PinnedBlockCheck pinned_block_check(void const* pointer) noexcept;

class HostAllocator final : public std::enable_shared_from_this<HostAllocator> {
 public:
  // Throws StatusError: CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT for another struct size, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, and CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT for another
  // kind or a missing allocate or deallocate.
  explicit HostAllocator(cugeo_geometry_cudf_allocator const& allocator);
  HostAllocator(HostAllocator const&) = delete;
  HostAllocator& operator=(HostAllocator const&) = delete;
  ~HostAllocator();

  // A block from the application's allocator, charged at `bytes`. Throws
  // HostAllocationFailed when the allocator refuses, and, after returning the
  // block, when the first block is not page-locked memory with a device
  // address in the current CUDA context, naming which; when a query of the
  // first block fails, it returns the block and throws StatusError with the
  // failure's class (pinned_block_check).
  void* allocate(std::size_t bytes, std::size_t alignment);
  // Uncharges the block, then returns it to the allocator. The caller has
  // retired every use of it.
  void deallocate(void* pointer, std::size_t bytes, std::size_t alignment) noexcept;

  [[nodiscard]] std::uint64_t used_bytes() const noexcept {
    return used_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t peak_bytes() const noexcept {
    return peak_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] bool staging_routed() const noexcept {
    return staging_routed_.load(std::memory_order_relaxed);
  }
  void note_staging_displaced() noexcept {
    staging_routed_.store(false, std::memory_order_relaxed);
  }

  // Once armed, destruction of the last reference invokes allocator.release.
  void arm_release() noexcept { armed_.store(true, std::memory_order_release); }

 private:
  cugeo_geometry_cudf_allocator const allocator_;
  std::atomic<std::uint64_t> used_{0};
  std::atomic<std::uint64_t> peak_{0};
  std::atomic<bool> staging_routed_{true};
  std::atomic<bool> armed_{false};
  std::atomic<bool> checked_{false};
};

// The cugeo-geometry-cuda child's cugeo_geometry_cuda_pinned_allocator: lends `allocator`'s
// blocks to the child, charged to it, and refuses with
// CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED when it refuses, CUGEO_GEOMETRY_CUDA_CAPACITY when a query
// of the first block exhausts device memory, and CUGEO_GEOMETRY_CUDA_DEVICE_ERROR when one
// fails otherwise. The child holds a reference to
// the allocator until its release.
class SpatialChildPinnedAllocator final {
 public:
  explicit SpatialChildPinnedAllocator(std::shared_ptr<HostAllocator> allocator);
  SpatialChildPinnedAllocator(SpatialChildPinnedAllocator const&) = delete;
  SpatialChildPinnedAllocator& operator=(SpatialChildPinnedAllocator const&) = delete;

  // Valid until the child calls release, or, when the child's creation
  // fails, until this object is destroyed.
  [[nodiscard]] cugeo_geometry_cuda_pinned_allocator const& callbacks() const noexcept { return callbacks_; }
  // After the child is created: its release drops the reference.
  void hand_over() noexcept { static_cast<void>(state_.release()); }

 private:
  std::unique_ptr<std::shared_ptr<HostAllocator>> state_;
  cugeo_geometry_cuda_pinned_allocator callbacks_{};
};

}
