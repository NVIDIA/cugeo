// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Forwarded allocations must be freed before these borrowed callback states leave scope.

#include <rmm/aligned.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>

#if !defined(CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING)
#error "CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING must be defined by the build"
#endif

struct DenialState final {
  std::uint64_t allocations{};
  std::uint64_t forwarded{};
};

class CurrentResourceDenial final {
 public:
  explicit CurrentResourceDenial(DenialState& state)
      : state_(state),
        resource_(allocate, deallocate, this, this),
        previous_(rmm::mr::set_current_device_resource(Any{resource_}))
  {
  }
  CurrentResourceDenial(CurrentResourceDenial const&) = delete;
  CurrentResourceDenial& operator=(CurrentResourceDenial const&) = delete;
  ~CurrentResourceDenial()
  {
    assert(live_ == 0);
    auto removed =
        rmm::mr::set_current_device_resource(std::move(previous_));
    assert(rmm::device_async_resource_ref{removed} ==
           rmm::device_async_resource_ref{resource_});
  }

 private:
  using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;

  static void* allocate(std::size_t bytes, ::cuda::stream_ref stream,
                        void* opaque)
  {
    auto& self = *static_cast<CurrentResourceDenial*>(opaque);
#if CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING
    (void)bytes;
    (void)stream;
    ++self.state_.allocations;
    throw std::bad_alloc{};
#else
    auto* pointer =
        rmm::device_async_resource_ref{self.previous_}.allocate(
            stream, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
    ++self.state_.forwarded;
    ++self.live_;
    return pointer;
#endif
  }

  static void deallocate(void* pointer, std::size_t bytes,
                         ::cuda::stream_ref stream, void* opaque)
  {
#if CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING
    (void)pointer;
    (void)bytes;
    (void)stream;
    (void)opaque;
#else
    auto& self = *static_cast<CurrentResourceDenial*>(opaque);
    --self.live_;
    rmm::device_async_resource_ref{self.previous_}.deallocate(
        stream, pointer, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
#endif
  }

  DenialState& state_;
  std::uint64_t live_{};
  rmm::mr::callback_memory_resource resource_;
  Any previous_;
};
