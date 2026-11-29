// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host validation of caller-owned C ABI buffer descriptors, shared by the
// Helmert, frame, geocentric, and route entry points.
//
// A descriptor addresses `count` rows of device memory. A byte span is the
// half-open address interval [begin, end) that those rows touch; a zero-row
// descriptor has no span. The span helpers assume a descriptor that already
// passed its validity check, so their address arithmetic cannot overflow.
#pragma once

#include "cugeo/proj/proj.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>

namespace cugeo_proj_abi {

// True when `b` is a current-ABI fp64 column of `n` rows: zero reserved
// field, matching count, an 8-byte aligned first element and stride of at
// least 8 bytes, and every row inside `extent_bytes`. A zero-row column may
// have a null pointer.
inline bool buffer_ok(const cugeo_proj_buffer &b, size_t n) {
  if (b.abi_size != sizeof(cugeo_proj_buffer) || b.reserved != 0 || b.count != n ||
      b.stride_bytes < sizeof(double) ||
      b.stride_bytes % alignof(double) != 0) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(b.data);
  if (b.extent_bytes > UINTPTR_MAX - base ||
      b.offset_bytes > UINTPTR_MAX - base ||
      (base + b.offset_bytes) % alignof(double) != 0)
    return false;
  if (n == 0) return b.offset_bytes <= b.extent_bytes;
  if (b.data == nullptr || n - 1 > (SIZE_MAX - b.offset_bytes) / b.stride_bytes)
    return false;
  size_t last = b.offset_bytes + (n - 1) * b.stride_bytes;
  return last <= b.extent_bytes && sizeof(double) <= b.extent_bytes - last;
}

// True when `b` is a current-ABI one-byte row-status column of `n` rows with
// a nonzero stride and every row inside `extent_bytes`.
inline bool status_ok(const cugeo_proj_status_buffer &b, size_t n) {
  if (b.abi_size != sizeof(cugeo_proj_status_buffer) || b.reserved != 0 ||
      b.count != n || b.stride_bytes == 0) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(b.data);
  if (b.extent_bytes > UINTPTR_MAX - base) return false;
  if (n == 0) return b.offset_bytes <= b.extent_bytes;
  if (b.data == nullptr || n - 1 > (SIZE_MAX - b.offset_bytes) / b.stride_bytes)
    return false;
  return b.offset_bytes + (n - 1) * b.stride_bytes < b.extent_bytes;
}

// True when `b` is null (no bitmap) or a current-ABI validity bitmap of `n`
// bits starting at `bit_offset` whose bytes lie inside `extent_bytes`.
inline bool bitmap_ok(const cugeo_proj_bitmap *b, size_t n) {
  if (b == nullptr) return true;
  if (b->abi_size != sizeof(cugeo_proj_bitmap) || b->reserved != 0 || b->count != n ||
      b->bit_offset > SIZE_MAX - n) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(b->data);
  if (b->extent_bytes > UINTPTR_MAX - base) return false;
  if (n == 0) return b->bit_offset / 8 <= b->extent_bytes;
  if (b->data == nullptr || b->bit_offset + n > SIZE_MAX - 7) return false;
  return (b->bit_offset + n + 7) / 8 <= b->extent_bytes;
}

// True when both columns address the same rows: exact in-place execution.
inline bool same_layout(const cugeo_proj_buffer &a, const cugeo_proj_buffer &b) {
  return a.data == b.data && a.offset_bytes == b.offset_bytes &&
         a.stride_bytes == b.stride_bytes;
}

// True when an fp64 element of one column of `n` rows can share a byte with
// an element of the other. Interleaved columns of equal stride whose elements
// never meet do not overlap.
inline bool may_overlap(const cugeo_proj_buffer &a, const cugeo_proj_buffer &b, size_t n) {
  if (n == 0) return false;
  const uintptr_t a_first = reinterpret_cast<uintptr_t>(a.data) + a.offset_bytes;
  const uintptr_t b_first = reinterpret_cast<uintptr_t>(b.data) + b.offset_bytes;
  const uintptr_t a_last = a_first + (n - 1) * a.stride_bytes + sizeof(double);
  const uintptr_t b_last = b_first + (n - 1) * b.stride_bytes + sizeof(double);
  if (a_last <= b_first || b_last <= a_first) return false;
  if (a.stride_bytes == b.stride_bytes) {
    const size_t distance = a_first > b_first ? a_first - b_first
                                              : b_first - a_first;
    const size_t delta = distance % a.stride_bytes;
    return delta < sizeof(double) || a.stride_bytes - delta < sizeof(double);
  }
  return true;
}

struct ByteSpan {
  uintptr_t begin;
  uintptr_t end;
  bool present;
};

inline ByteSpan buffer_span(const cugeo_proj_buffer &b, size_t n) {
  if (n == 0) return {0, 0, false};
  const uintptr_t begin = reinterpret_cast<uintptr_t>(b.data) + b.offset_bytes;
  return {begin, begin + (n - 1) * b.stride_bytes + sizeof(double), true};
}

inline ByteSpan status_span(const cugeo_proj_status_buffer &b, size_t n) {
  if (n == 0) return {0, 0, false};
  const uintptr_t begin = reinterpret_cast<uintptr_t>(b.data) + b.offset_bytes;
  return {begin, begin + (n - 1) * b.stride_bytes + 1, true};
}

// A null bitmap has no span.
inline ByteSpan bitmap_span(const cugeo_proj_bitmap *b, size_t n) {
  if (b == nullptr || n == 0) return {0, 0, false};
  const uintptr_t base = reinterpret_cast<uintptr_t>(b->data);
  return {base + b->bit_offset / 8,
          base + (b->bit_offset + n + 7) / 8, true};
}

inline bool spans_overlap(ByteSpan a, ByteSpan b) {
  return a.present && b.present && a.begin < b.end && b.begin < a.end;
}

// True when `pointer` is null, is memory owned by context `expected`, or is
// device memory no context owns, such as stream-ordered pool memory, that the
// device of `expected` maps read-write while `expected` is current. Calls the
// CUDA driver; does not synchronize.
inline bool pointer_in_context(const void *pointer, CUcontext expected) {
  if (pointer == nullptr) return true;
  const auto address = reinterpret_cast<CUdeviceptr>(pointer);
  CUcontext owner = nullptr;
  if (cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, address) !=
      CUDA_SUCCESS)
    return false;
  if (owner != nullptr) return owner == expected;
  CUcontext current = nullptr;
  unsigned int memory_type = 0;
  unsigned long long access = CU_POINTER_ATTRIBUTE_ACCESS_FLAG_NONE;
  return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == expected &&
         cuPointerGetAttribute(&memory_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                               address) == CUDA_SUCCESS &&
         memory_type == CU_MEMORYTYPE_DEVICE &&
         cuPointerGetAttribute(&access, CU_POINTER_ATTRIBUTE_ACCESS_FLAGS,
                               address) == CUDA_SUCCESS &&
         access == CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE;
}

}  // namespace cugeo_proj_abi
