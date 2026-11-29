// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "host_allocator_resource.hpp"

#include "api_boundary.hpp"
#include "cuda_status.hpp"

#include <cuda.h>

namespace cugeo::geometry::cudf::detail {
namespace {

cugeo_geometry_cudf_allocator validated(cugeo_geometry_cudf_allocator const& allocator) {
  if (allocator.struct_size != sizeof(cugeo_geometry_cudf_allocator)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "host allocator ABI");
  }
  if (allocator.reserved0 != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "host allocator reserved field");
  }
  for (auto const word : allocator.reserved) {
    if (word != 0) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "host allocator reserved field");
  }
  if (allocator.kind != CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "host allocator kind");
  }
  if (allocator.allocate == nullptr || allocator.deallocate == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "host allocator callbacks");
  }
  return allocator;
}

using Shared = std::shared_ptr<HostAllocator>;

HostAllocator& state_of(void* opaque) noexcept { return **static_cast<Shared*>(opaque); }

cugeo_geometry_cuda_status child_allocate(void* state, std::uint64_t bytes, std::uint64_t alignment,
                            void** out) {
  try {
    *out = state_of(state).allocate(bytes, alignment);
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
  } catch (StatusError const& error) {
    *out = nullptr;
    return error.status() == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  } catch (...) {
    *out = nullptr;
    return CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
  }
}

void child_deallocate(void* state, void* pointer, std::uint64_t bytes,
                      std::uint64_t alignment) {
  state_of(state).deallocate(pointer, bytes, alignment);
}

void child_release(void* state) { delete static_cast<Shared*>(state); }

}

HostAllocator::HostAllocator(cugeo_geometry_cudf_allocator const& allocator)
    : allocator_(validated(allocator)) {}

HostAllocator::~HostAllocator() {
  if (armed_.load(std::memory_order_acquire) && allocator_.release != nullptr) {
    allocator_.release(allocator_.user_data);
  }
}

PinnedBlockCheck pinned_block_check(void const* pointer) noexcept {
  CUmemorytype type{};
  CUpointer_attribute attribute = CU_POINTER_ATTRIBUTE_MEMORY_TYPE;
  void* value = &type;
  // The plural query reports unregistered (pageable) memory as type 0
  // instead of failing, so any error is the query's own.
  if (auto const queried = cuPointerGetAttributes(1, &attribute, &value,
                                                  reinterpret_cast<CUdeviceptr>(pointer));
      queried != CUDA_SUCCESS) {
    return {cuda_status_class(queried),
            "host allocator block check: the memory-type query failed"};
  }
  if (type != CU_MEMORYTYPE_HOST) {
    return {CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
            "host allocator returned memory that is not page-locked"};
  }
  CUdeviceptr device{};
  // CUDA_ERROR_INVALID_VALUE is the driver's answer for page-locked memory
  // not mapped into the current context.
  auto const mapped = cuMemHostGetDevicePointer(&device, const_cast<void*>(pointer), 0);
  if (mapped == CUDA_ERROR_INVALID_VALUE || (mapped == CUDA_SUCCESS && device == 0)) {
    return {CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
            "host allocator returned page-locked memory without a device address in the "
            "context's CUDA context"};
  }
  if (mapped != CUDA_SUCCESS) {
    return {cuda_status_class(mapped),
            "host allocator block check: the device-address query failed"};
  }
  return {CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr};
}

void* HostAllocator::allocate(std::size_t bytes, std::size_t alignment) {
  void* pointer = nullptr;
  auto const status = allocator_.allocate(allocator_.user_data, bytes, alignment, 0, &pointer);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS || (pointer == nullptr && bytes != 0)) {
    throw host_allocation_failure(
        "host allocator refused %zu bytes of host pinned memory (status %d)", bytes,
        static_cast<int>(status));
  }
  if (pointer == nullptr) return nullptr;
  if (!checked_.load(std::memory_order_acquire)) {
    if (auto const check = pinned_block_check(pointer); check.status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      allocator_.deallocate(allocator_.user_data, pointer, bytes, alignment, 0);
      if (check.status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED) throw HostAllocationFailed{check.reason};
      throw StatusError(check.status, check.reason);
    }
    checked_.store(true, std::memory_order_release);
  }
  auto const used = used_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
  auto peak = peak_.load(std::memory_order_relaxed);
  while (used > peak && !peak_.compare_exchange_weak(peak, used, std::memory_order_relaxed)) {
  }
  return pointer;
}

void HostAllocator::deallocate(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
  if (pointer == nullptr) return;
  used_.fetch_sub(bytes, std::memory_order_relaxed);
  allocator_.deallocate(allocator_.user_data, pointer, bytes, alignment, 0);
}

SpatialChildPinnedAllocator::SpatialChildPinnedAllocator(std::shared_ptr<HostAllocator> allocator)
    : state_(std::make_unique<Shared>(std::move(allocator))) {
  callbacks_.struct_size = sizeof(callbacks_);
  callbacks_.user_data = state_.get();
  callbacks_.allocate = child_allocate;
  callbacks_.deallocate = child_deallocate;
  callbacks_.release = child_release;
}

}
