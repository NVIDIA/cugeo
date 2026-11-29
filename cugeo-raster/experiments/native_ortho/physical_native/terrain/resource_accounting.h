// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <utility>

namespace cugeo_terrain_resources {
// Charges cover persistent device allocation extents, including live leases
// after eviction. Admission reservations contribute to the charged high water.
class Budget {
  mutable std::mutex mutex;
  size_t capacity, live = 0, peak = 0;
public:
  explicit Budget(size_t bytes) : capacity(bytes) {}
  bool reserve(size_t bytes) {
    std::lock_guard<std::mutex> guard(mutex);
    if (bytes > capacity - live) return false;
    live += bytes;
    if (live > peak) peak = live;
    return true;
  }
  void release(size_t bytes) {
    std::lock_guard<std::mutex> guard(mutex);
    if (bytes > live) std::abort();
    live -= bytes;
  }
  void info(size_t *out) const {
    std::lock_guard<std::mutex> guard(mutex);
    out[0] = capacity; out[1] = live; out[2] = peak;
  }
};
class Charge {
  std::shared_ptr<Budget> budget;
  size_t bytes = 0;
public:
  Charge() = default;
  explicit Charge(std::shared_ptr<Budget> owner) : budget(std::move(owner)) {}
  Charge(const Charge &) = delete;
  Charge &operator=(const Charge &) = delete;
  Charge(Charge &&other) noexcept : budget(std::move(other.budget)), bytes(other.bytes) {
    other.bytes = 0;
  }
  bool resize(size_t size) {
    if (budget) {
      if (size > bytes && !budget->reserve(size - bytes)) return false;
      if (size < bytes) budget->release(bytes - size);
    }
    bytes = size;
    return true;
  }
  ~Charge() { if (budget) budget->release(bytes); }
};
template <class T> size_t external_leases(const std::shared_ptr<T> &owner) {
  return owner.use_count() - 1;
}
}
