// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device_allocator_resource.hpp"

#include "api_boundary.hpp"

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

namespace cugeo::geometry::cudf::detail {
namespace {

std::uintptr_t handle(::cuda::stream_ref stream) noexcept {
  return reinterpret_cast<std::uintptr_t>(stream.get());
}

}

DeviceAllocatorResource::Callbacks::~Callbacks() {
  if (armed.load(std::memory_order_acquire) && allocator.release != nullptr) {
    allocator.release(allocator.user_data);
  }
}

DeviceAllocatorResource::DeviceAllocatorResource(cugeo_geometry_cudf_allocator const& allocator) {
  if (allocator.struct_size != sizeof(cugeo_geometry_cudf_allocator)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "device allocator ABI");
  }
  if (allocator.reserved0 != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "device allocator reserved field");
  }
  for (auto const word : allocator.reserved) {
    if (word != 0) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "device allocator reserved field");
  }
  if (allocator.kind != CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "device allocator kind");
  }
  if (allocator.allocate == nullptr || allocator.deallocate == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "device allocator callbacks");
  }
  callbacks_ = std::make_shared<Callbacks>(allocator);
}

void* DeviceAllocatorResource::allocate(::cuda::stream_ref stream, std::size_t bytes,
                                        std::size_t alignment) {
  auto const& allocator = callbacks_->allocator;
  void* pointer = nullptr;
  auto const status = allocator.allocate(allocator.user_data, bytes, alignment, handle(stream),
                                         &pointer);
  if (status == CUGEO_GEOMETRY_CUDF_SUCCESS && pointer != nullptr) return pointer;
  if (status == CUGEO_GEOMETRY_CUDF_SUCCESS && bytes == 0) return nullptr;
  throw rmm::out_of_memory{"device allocator refused " + std::to_string(bytes) +
                           " bytes (status " + std::to_string(status) + ")"};
}

void DeviceAllocatorResource::deallocate(::cuda::stream_ref stream, void* pointer,
                                         std::size_t bytes, std::size_t alignment) noexcept {
  if (pointer == nullptr) return;
  auto const& allocator = callbacks_->allocator;
  allocator.deallocate(allocator.user_data, pointer, bytes, alignment, handle(stream));
}

std::uint64_t DeviceAllocatorResource::reserve_bytes() const noexcept {
  auto const& allocator = callbacks_->allocator;
  if (allocator.available == nullptr) return 0;
  std::uint64_t bytes{};
  return allocator.available(allocator.user_data, &bytes) == CUGEO_GEOMETRY_CUDF_SUCCESS ? bytes : 0;
}

void* DeviceAllocatorResource::allocate_sync(std::size_t bytes, std::size_t alignment) {
  auto* pointer = allocate(::cuda::stream_ref{cudaStream_t{}}, bytes, alignment);
  if (cudaStreamSynchronize(cudaStream_t{}) != cudaSuccess) {
    deallocate(::cuda::stream_ref{cudaStream_t{}}, pointer, bytes, alignment);
    throw rmm::bad_alloc{"device allocator synchronization"};
  }
  return pointer;
}

void DeviceAllocatorResource::deallocate_sync(void* pointer, std::size_t bytes,
                                              std::size_t alignment) noexcept {
  if (pointer == nullptr) return;
  if (cudaDeviceSynchronize() != cudaSuccess) {
    // Work on any stream may still use the block: keep it, and the
    // callbacks, so the allocator neither gets it back nor is released.
    static_cast<void>(cudaGetLastError());
    static_cast<void>(new std::shared_ptr<Callbacks>(callbacks_));
    return;
  }
  deallocate(::cuda::stream_ref{cudaStream_t{}}, pointer, bytes, alignment);
}

}
