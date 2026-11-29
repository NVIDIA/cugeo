// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory_resource>
#include <utility>

namespace cugeo::geometry::cudf::detail {

class RefCounted {
 public:
  RefCounted(RefCounted const&) = delete;
  RefCounted& operator=(RefCounted const&) = delete;

  void retain() noexcept {
    auto current = references_.load(std::memory_order_relaxed);
    for (;;) {
      if (current == std::numeric_limits<std::uint64_t>::max()) std::terminate();
      if (references_.compare_exchange_weak(current, current + 1,
                                            std::memory_order_relaxed,
                                            std::memory_order_relaxed)) {
        return;
      }
    }
  }

  // A release at count zero is a caller over-release; terminating before the
  // decrement keeps the count from wrapping into a live-looking value.
  void release() noexcept {
    auto current = references_.load(std::memory_order_relaxed);
    for (;;) {
      if (current == 0) std::terminate();
      if (references_.compare_exchange_weak(current, current - 1,
                                            std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
        break;
      }
    }
    if (current == 1) destroy();
  }

  // True while the caller's reference is the only one: no retained handle,
  // alias owner or import can observe the object.
  bool uniquely_referenced() const noexcept {
    return references_.load(std::memory_order_acquire) == 1;
  }

  std::uint64_t reference_count_for_test() const noexcept {
    return references_.load(std::memory_order_relaxed);
  }

  void seed_reference_count_for_test(std::uint64_t value) noexcept {
    references_.store(value, std::memory_order_relaxed);
  }

 protected:
  explicit RefCounted(std::pmr::memory_resource* resource) noexcept
      : resource_(resource) {}
  virtual ~RefCounted() = default;
  std::pmr::memory_resource* resource() const noexcept { return resource_; }

 private:
  virtual void destroy() noexcept = 0;
  std::atomic<std::uint64_t> references_{1};
  std::pmr::memory_resource* resource_;
};

template <class T, class... Args>
T* allocate_object(std::pmr::memory_resource* resource, Args&&... args) {
  void* storage = resource->allocate(sizeof(T), alignof(T));
  try {
    return ::new (storage) T(resource, std::forward<Args>(args)...);
  } catch (...) {
    resource->deallocate(storage, sizeof(T), alignof(T));
    throw;
  }
}

template <class T>
void destroy_object(T* object) noexcept {
  auto* resource = object->resource_for_destroy();
  object->~T();
  resource->deallocate(object, sizeof(T), alignof(T));
}

}
