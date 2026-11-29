// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// CountingResource: an interop::device_resource over cudaMalloc that counts
// what it serves, for tests that show where a consumer's device memory comes
// from and that it is all returned.
//
// resource() returns an rmm callback resource sharing one Counts with this
// object and every other resource() it returned: `live` is the bytes
// allocated and not yet deallocated, `allocations` the number of successful
// allocations. While `refuse` is set, allocation throws rmm::out_of_memory and
// counts nothing. Allocations are 256-byte aligned and stream-ordered on the
// stream the caller passes. Counts outlives every resource built on it, so a
// test may drop the CountingResource while the consumer still holds memory.
#pragma once

#include <cugeo/geometry/cudf_interop/runtime/resource.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace cugeo_geometry_cudf_interop_test_support {

struct CountingResource {
  struct Counts {
    std::atomic<std::uint64_t> live{0}, allocations{0};
    std::atomic<bool> refuse{false};
  };
  std::shared_ptr<Counts> counts = std::make_shared<Counts>();

  cugeo::geometry::cudf_interop::device_resource resource() const {
    return rmm::mr::callback_memory_resource(
        [counts = counts](std::size_t size, cuda::stream_ref stream, void*) -> void* {
          if (counts->refuse.load()) throw rmm::out_of_memory("CountingResource refusal");
          auto* pointer = rmm::mr::cuda_memory_resource{}.allocate(stream, size, 256);
          counts->live.fetch_add(size);
          counts->allocations.fetch_add(1);
          return pointer;
        },
        [counts = counts](void* pointer, std::size_t size, cuda::stream_ref stream, void*) {
          rmm::mr::cuda_memory_resource{}.deallocate(stream, pointer, size, 256);
          counts->live.fetch_sub(size);
        });
  }
};

}  // namespace cugeo_geometry_cudf_interop_test_support
