// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.hpp>

#include <array>
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <new>
#include <optional>

namespace {
std::atomic<std::size_t> allocation_count{0};
}

void *operator new(std::size_t bytes) {
  allocation_count.fetch_add(1, std::memory_order_relaxed);
  if (void *pointer = std::malloc(bytes)) return pointer;
  throw std::bad_alloc();
}

void *operator new[](std::size_t bytes) {
  allocation_count.fetch_add(1, std::memory_order_relaxed);
  if (void *pointer = std::malloc(bytes)) return pointer;
  throw std::bad_alloc();
}

void operator delete(void *pointer) noexcept { std::free(pointer); }
void operator delete[](void *pointer) noexcept { std::free(pointer); }
void operator delete(void *pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void *pointer, std::size_t) noexcept {
  std::free(pointer);
}

int main() {
  cugeo::raster::memory_admission admission(4 * 1024, 4);
  std::array<std::optional<cugeo::raster::memory_lease>, 4> leases;

  allocation_count.store(0, std::memory_order_relaxed);
  for (auto &lease : leases) {
    lease = admission.try_admit(1024, 256);
    assert(lease.has_value());
  }
  assert(!admission.try_admit(1024, 256).has_value());
  assert(allocation_count.load(std::memory_order_relaxed) == 0);

  auto *first_slot = leases[0]->native_handle();
  allocation_count.store(0, std::memory_order_relaxed);
  for (auto &lease : leases) lease->close();
  assert(allocation_count.load(std::memory_order_relaxed) == 0);

  auto recycled = admission.try_admit(1024, 256);
  assert(recycled.has_value());
  assert(recycled->native_handle() == first_slot);
  recycled->close();
  return 0;
}
