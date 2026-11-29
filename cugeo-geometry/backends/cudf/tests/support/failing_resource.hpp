// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FailingResource: a std::pmr::memory_resource over
// std::pmr::new_delete_resource() that refuses chosen allocation requests with
// std::bad_alloc, for allocation-failure sweeps of host-side owners.
//
// Requests are numbered from 0 in call order; a refused request counts. The
// constructor picks the first refused request (`never` refuses none) and
// whether only that request fails (Refuse::once) or it and every later one
// (Refuse::from_then_on). fail_next() refuses the next request once. A
// deallocation that does not match a live allocation's count or bytes aborts.
// Not thread-safe; equal only to itself.
#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory_resource>
#include <new>

namespace cugeo::geometry::cudf::test {

class FailingResource final : public std::pmr::memory_resource {
 public:
  static constexpr std::size_t never = std::numeric_limits<std::size_t>::max();
  enum class Refuse { once, from_then_on };

  explicit FailingResource(std::size_t fail_at = never, Refuse refuse = Refuse::once) noexcept
      : fail_at_(fail_at), refuse_(refuse) {}
  FailingResource(FailingResource const&) = delete;
  FailingResource& operator=(FailingResource const&) = delete;

  void fail_next() noexcept {
    fail_at_ = requests_;
    refuse_ = Refuse::once;
  }
  // Requests made so far, refused ones included.
  [[nodiscard]] std::size_t requests() const noexcept { return requests_; }
  [[nodiscard]] std::size_t refusals() const noexcept { return refusals_; }
  // Allocations, and their bytes, not yet deallocated.
  [[nodiscard]] std::size_t outstanding() const noexcept { return outstanding_; }
  [[nodiscard]] std::size_t outstanding_bytes() const noexcept { return outstanding_bytes_; }

 private:
  void* do_allocate(std::size_t bytes, std::size_t alignment) override {
    auto const request = requests_++;
    if (request == fail_at_ || (refuse_ == Refuse::from_then_on && request > fail_at_)) {
      ++refusals_;
      throw std::bad_alloc{};
    }
    auto* pointer = std::pmr::new_delete_resource()->allocate(bytes, alignment);
    ++outstanding_;
    outstanding_bytes_ += bytes;
    return pointer;
  }
  void do_deallocate(void* pointer, std::size_t bytes, std::size_t alignment) override {
    if (outstanding_ == 0 || outstanding_bytes_ < bytes) {
      std::fprintf(stderr, "FailingResource: deallocation of %zu bytes matches no live allocation\n", bytes);
      std::abort();
    }
    --outstanding_;
    outstanding_bytes_ -= bytes;
    std::pmr::new_delete_resource()->deallocate(pointer, bytes, alignment);
  }
  bool do_is_equal(std::pmr::memory_resource const& other) const noexcept override {
    return this == &other;
  }

  std::size_t fail_at_;
  Refuse refuse_;
  std::size_t requests_{};
  std::size_t refusals_{};
  std::size_t outstanding_{};
  std::size_t outstanding_bytes_{};
};

}
