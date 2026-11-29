// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Test-only device allocation caps (StageFaults): `upstream`, refusing every
// allocation of more than `limit` bytes as out of device memory
// (rmm::out_of_memory naming `subject`). Must outlive every allocation made
// through it.

#include <cuda/memory_resource>
#include <cuda/stream_ref>
#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage {

class CappedDeviceResource final {
 public:
  CappedDeviceResource(rmm::device_async_resource_ref upstream, std::uint64_t limit,
                       char const* subject)
      : upstream_(upstream), limit_(limit), subject_(subject) {}

  RMM_CONSTEXPR_FRIEND void get_property(CappedDeviceResource const&,
                                         ::cuda::mr::device_accessible) noexcept {}
  friend bool operator==(CappedDeviceResource const& left,
                         CappedDeviceResource const& right) noexcept {
    return &left == &right;
  }
  friend bool operator!=(CappedDeviceResource const& left,
                         CappedDeviceResource const& right) noexcept {
    return !(left == right);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    refuse(bytes);
    return upstream_.allocate_sync(bytes, alignment);
  }
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
    upstream_.deallocate_sync(pointer, bytes, alignment);
  }
  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    refuse(bytes);
    return upstream_.allocate(stream, bytes, alignment);
  }
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept {
    upstream_.deallocate(stream, pointer, bytes, alignment);
  }

 private:
  void refuse(std::size_t bytes) const {
    if (bytes > limit_) throw rmm::out_of_memory(subject_);
  }

  rmm::device_async_resource_ref upstream_;
  std::uint64_t limit_;
  char const* subject_;
};

}
