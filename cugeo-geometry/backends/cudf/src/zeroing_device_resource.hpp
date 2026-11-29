// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <new>

namespace cugeo::geometry::cudf::detail {

// Some dependency algorithms use look-back or persistent slots whose unused
// allocation tail is still observed by supported initcheck. Initialize every
// allocation while preserving the query resource as the sole owner.
class ZeroingDeviceResource final {
 public:
  // Without a construction-time stream (the Arrow export reservation case),
  // allocate_sync clears on the per-thread default stream and waits for that
  // clear, so the zeroes are complete before the pointer is returned.
  explicit ZeroingDeviceResource(rmm::device_async_resource_ref upstream)
      : upstream_(upstream)
  {
  }

  explicit ZeroingDeviceResource(rmm::device_async_resource_ref upstream,
                                 ::cuda::stream_ref stream)
      : upstream_(upstream), sync_stream_(stream.get()), use_sync_stream_(true)
  {
  }

  RMM_CONSTEXPR_FRIEND void get_property(ZeroingDeviceResource const&,
                                         ::cuda::mr::device_accessible) noexcept
  {
  }

  friend bool operator==(ZeroingDeviceResource const& left,
                         ZeroingDeviceResource const& right) noexcept
  {
    return &left == &right;
  }

  friend bool operator!=(ZeroingDeviceResource const& left,
                         ZeroingDeviceResource const& right) noexcept
  {
    return !(left == right);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    auto* pointer = upstream_.allocate_sync(bytes, alignment);
    if (bytes != 0) {
      auto completed = cudaSuccess;
      if (use_sync_stream_) {
        auto const cleared =
            cudaMemsetAsync(pointer, 0, bytes, sync_stream_);
        completed = cleared == cudaSuccess
                        ? cudaStreamSynchronize(sync_stream_)
                        : cleared;
      } else {
        // cudaMemset targets the legacy default stream and may return before
        // the clear completes; the non-blocking execution stream is not
        // ordered after it. Clear and wait explicitly instead.
        auto const cleared =
            cudaMemsetAsync(pointer, 0, bytes, cudaStreamPerThread);
        completed = cleared == cudaSuccess
                        ? cudaStreamSynchronize(cudaStreamPerThread)
                        : cleared;
      }
      if (completed != cudaSuccess) {
        upstream_.deallocate_sync(pointer, bytes, alignment);
        throw std::bad_alloc{};
      }
    }
    return pointer;
  }

  void deallocate_sync(void* pointer, std::size_t bytes,
                       std::size_t alignment) noexcept
  {
    upstream_.deallocate_sync(pointer, bytes, alignment);
  }

  void* allocate(::cuda::stream_ref stream, std::size_t bytes,
                 std::size_t alignment)
  {
    auto* pointer = upstream_.allocate(stream, bytes, alignment);
    if (bytes != 0 &&
        cudaMemsetAsync(pointer, 0, bytes, stream.get()) != cudaSuccess) {
      upstream_.deallocate(stream, pointer, bytes, alignment);
      throw std::bad_alloc{};
    }
    return pointer;
  }

  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    upstream_.deallocate(stream, pointer, bytes, alignment);
  }

 private:
  rmm::device_async_resource_ref upstream_;
  cudaStream_t sync_stream_{};
  bool use_sync_stream_{};
};

static_assert(::cuda::mr::resource_with<ZeroingDeviceResource,
                                     ::cuda::mr::device_accessible>);

}
