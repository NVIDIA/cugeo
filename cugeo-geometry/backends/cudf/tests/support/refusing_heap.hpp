// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RefusingHeap: while one is alive on a thread, every global operator new on
// that thread (plain and aligned; the nothrow and array forms reach these)
// throws std::bad_alloc, as an exhausted heap does. Other threads and malloc
// are unaffected. Replaces the global allocation functions: include in exactly
// one translation unit of a test executable.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace cugeo::geometry::cudf::test {

inline thread_local bool heap_refused = false;

class RefusingHeap final {
 public:
  RefusingHeap() noexcept : previous_(heap_refused) { heap_refused = true; }
  ~RefusingHeap() { heap_refused = previous_; }
  RefusingHeap(RefusingHeap const&) = delete;
  RefusingHeap& operator=(RefusingHeap const&) = delete;

 private:
  bool previous_;
};

}

// Out of line: inlined into a caller, GCC pairs the free below with the
// caller's new expression and reports a mismatched deallocation.
[[gnu::noinline]] void* operator new(std::size_t bytes) {
  if (cugeo::geometry::cudf::test::heap_refused) throw std::bad_alloc{};
  if (void* pointer = std::malloc(std::max<std::size_t>(bytes, 1))) return pointer;
  throw std::bad_alloc{};
}

[[gnu::noinline]] void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (cugeo::geometry::cudf::test::heap_refused) throw std::bad_alloc{};
  void* pointer = nullptr;
  if (posix_memalign(&pointer,
                     std::max(static_cast<std::size_t>(alignment), sizeof(void*)),
                     std::max<std::size_t>(bytes, 1)) == 0) {
    return pointer;
  }
  throw std::bad_alloc{};
}

[[gnu::noinline]] void operator delete(void* pointer) noexcept { std::free(pointer); }
[[gnu::noinline]] void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
[[gnu::noinline]] void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
[[gnu::noinline]] void operator delete(void* pointer, std::size_t,
                                       std::align_val_t) noexcept {
  std::free(pointer);
}
