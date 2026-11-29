// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A failing upstream for one context's device pool, shared by the live stage
// tests that fail each allocation of a program in turn.
#include "device_memory_limit_state.hpp"

#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace {

// The pool behind one context. While armed, its `fail_at`-th allocation
// (counting from 1; 0: none), and any while the context holds more than
// `cap` bytes, fails as the exhausted pool does: ::cuda::cuda_error with
// `error` (cudaErrorMemoryAllocation unless set).
struct FailingPool final {
  struct Shared final {
    explicit Shared(cugeo::geometry::cudf::detail::LimitedDeviceResource::State& owner)
        : state(owner), pool(std::move(owner.upstream)) {}
    cugeo::geometry::cudf::detail::LimitedDeviceResource::State& state;
    ::cuda::mr::any_resource<::cuda::mr::device_accessible> pool;
    std::atomic<bool> armed{false};
    std::atomic<std::uint64_t> allocations{0};
    std::atomic<std::uint64_t> fail_at{0};
    std::atomic<std::uint64_t> cap{UINT64_MAX};
    std::atomic<cudaError_t> error{cudaErrorMemoryAllocation};
    std::atomic<std::uint64_t> failures{0};
  };

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    // The context charged this request before asking its upstream.
    if (shared->armed.load() && (++shared->allocations == shared->fail_at.load() ||
                                 shared->state.rmm_live_bytes.load() > shared->cap.load())) {
      ++shared->failures;
      throw ::cuda::cuda_error{shared->error.load(), "Failed to allocate memory from a memory pool"};
    }
    return rmm::device_async_resource_ref{shared->pool}.allocate(stream, bytes, alignment);
  }
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept {
    rmm::device_async_resource_ref{shared->pool}.deallocate(stream, pointer, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    auto* pointer = allocate(::cuda::stream_ref{cudaStream_t{}}, bytes, alignment);
    CHECK(cudaStreamSynchronize(cudaStream_t{}) == cudaSuccess, "failing pool sync");
    return pointer;
  }
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "failing pool sync");
    deallocate(::cuda::stream_ref{cudaStream_t{}}, pointer, bytes, alignment);
  }
  friend bool operator==(FailingPool const& left, FailingPool const& right) noexcept {
    return left.shared == right.shared;
  }
  friend bool operator!=(FailingPool const& left, FailingPool const& right) noexcept {
    return !(left == right);
  }
  friend constexpr void get_property(FailingPool const&, ::cuda::mr::device_accessible) noexcept {}

  std::shared_ptr<Shared> shared;
};

}
