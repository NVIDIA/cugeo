// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Process-wide host allocation fault hook for one test translation unit.
// fail_allocations refuses every operator-new request; count_allocations
// counts attempts without changing the allocator. No CUDA allocation is observed.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>

namespace cugeo_geometry_cudf_interop_test_support::host_allocation {
inline bool fail_allocations = false;
inline bool count_allocations = false;
inline std::size_t allocation_attempts = 0;
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
void* operator new(std::size_t size) {
  using namespace cugeo_geometry_cudf_interop_test_support::host_allocation;
  if (count_allocations) ++allocation_attempts;
  if (fail_allocations) throw std::bad_alloc();
  if (void* memory = std::malloc(size ? size : 1)) return memory;
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
#pragma GCC diagnostic pop
