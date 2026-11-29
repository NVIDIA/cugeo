// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the SDK allocator bridge over a caller's device memory resource and
// the facts an SDK context needs about that resource.
// Does not own: resource selection, pool policy or SDK contexts.
#pragma once
#include <cugeo/geometry/cuda/api.h>
#include <cuda/memory_resource>
#include <cuda/stream_ref>

namespace cugeo::geometry::cudf_interop {
using device_resource = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
// A device resource with the facts an SDK context needs: pool is the
// CUmemoryPool it allocates from (cuda_async_memory_resource) or null, and
// managed is true for CUDA managed memory.
struct engine_resource {
  device_resource resource;
  void* pool = nullptr;
  bool managed = false;
};
// Probes resource with one 256-byte allocation, deallocated on stream before
// returning. Throws what resource.allocate throws, or std::runtime_error when
// the driver cannot describe the allocation.
engine_resource describe_resource(device_resource resource, ::cuda::stream_ref stream);
// cugeo_geometry_cuda_device_allocator over one device resource, allocating in stream order
// on the stream the SDK passes. Allocation failure (rmm::out_of_memory, a
// std::bad_alloc that is not an rmm::bad_alloc, or a null pointer) is
// CUGEO_GEOMETRY_CUDA_CAPACITY; any other rmm::bad_alloc, which RMM raises for a CUDA
// allocation error other than cudaErrorMemoryAllocation, alignment other than
// 256 and any other exception are CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; the output is null on
// every failure. A failed deallocation terminates. cugeo_geometry_cuda_context_create
// takes ownership on success and calls release after the context and every
// child retire.
class sdk_allocator {
 public:
  explicit sdk_allocator(device_resource);
  const cugeo_geometry_cuda_device_allocator* descriptor() const { return &allocator_; }
 private:
  static cugeo_geometry_cuda_status allocate(void*,uint64_t,uint64_t,CUstream_st*,void**) noexcept;
  static void deallocate(void*,void*,uint64_t,uint64_t,CUstream_st*) noexcept;
  static void release(void*) noexcept;
  device_resource resource_;
  cugeo_geometry_cuda_device_allocator allocator_{};
};
} // namespace cugeo::geometry::cudf_interop
