// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: SDK allocation callbacks and device resource description.
// Does not own: device kernels, geometry or the caller's resource lifetime.
#include <cugeo/geometry/cudf_interop/runtime/resource.hpp>
#include <rmm/error.hpp>
#include <cuda.h>
#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
namespace cugeo::geometry::cudf_interop {
engine_resource describe_resource(device_resource resource, ::cuda::stream_ref stream) {
  void* probe=resource.allocate(stream,256,256);
  CUmemoryPool pool=nullptr;
  unsigned int managed=0;
  CUpointer_attribute attributes[]{CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,CU_POINTER_ATTRIBUTE_IS_MANAGED};
  void* values[]{&pool,&managed};
  const auto status=cuPointerGetAttributes(2,attributes,values,reinterpret_cast<CUdeviceptr>(probe));
  resource.deallocate(stream,probe,256,256);
  if (status!=CUDA_SUCCESS) throw std::runtime_error("cuGeo cannot describe the engine device resource");
  return {std::move(resource),pool,managed!=0};
}
sdk_allocator::sdk_allocator(device_resource resource) : resource_(std::move(resource)) {
  allocator_.struct_size=sizeof(allocator_);
  allocator_.user_data=this; allocator_.allocate=allocate; allocator_.deallocate=deallocate;
  allocator_.release=release;
}
void sdk_allocator::release(void* state) noexcept { delete static_cast<sdk_allocator*>(state); }
cugeo_geometry_cuda_status sdk_allocator::allocate(void* state,uint64_t bytes,uint64_t alignment,
    CUstream_st* stream,void** output) noexcept {
  *output=nullptr;
  if (alignment!=256 || bytes>std::numeric_limits<size_t>::max()) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  try {
    *output=static_cast<sdk_allocator*>(state)->resource_.allocate(::cuda::stream_ref{stream},bytes,alignment);
    return *output ? CUGEO_GEOMETRY_CUDA_SUCCESS : CUGEO_GEOMETRY_CUDA_CAPACITY;
  } catch (const rmm::out_of_memory&) { return CUGEO_GEOMETRY_CUDA_CAPACITY; }
  // RMM raises bare rmm::bad_alloc for CUDA allocation errors other than
  // cudaErrorMemoryAllocation, such as an illegal address: a device fault.
  catch (const rmm::bad_alloc&) { return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
  catch (const std::bad_alloc&) { return CUGEO_GEOMETRY_CUDA_CAPACITY; }
  catch (...) { return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
}
void sdk_allocator::deallocate(void* state,void* pointer,uint64_t bytes,uint64_t alignment,
    CUstream_st* stream) noexcept {
  try {
    static_cast<sdk_allocator*>(state)->resource_.deallocate(::cuda::stream_ref{stream},pointer,bytes,alignment);
  } catch (...) {
    // The C ABI has no deallocation result; continuing would report reclaimed
    // capacity that the resource never took back.
    std::cerr<<"cuGeo SDK device deallocation failed\n"; std::terminate();
  }
}
} // namespace cugeo::geometry::cudf_interop
