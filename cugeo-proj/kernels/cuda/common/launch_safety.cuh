// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/proj/proj.h"

#include <cuda/atomic>
#include <cuda_runtime_api.h>
#include <cstdint>

// CUDA's per-host-thread last-error slot can contain an error from an
// unrelated earlier runtime call. Never clear that slot to "prepare" for a
// launch. Public enqueue boundaries first call cugeo_proj_cuda_launch_ready() and
// reject an inherited error before they take submission ownership. After a
// clean preflight, launchers own the next immediate launch error and consume it
// through cugeo_proj_cuda_launch_result(). This preserves unrelated errors without
// leaving a library-owned error to poison later calls on the host thread.
__host__ __forceinline__ cudaError_t cugeo_proj_cuda_launch_ready() {
  return cudaPeekAtLastError();
}

__host__ __forceinline__ cudaError_t cugeo_proj_cuda_launch_result() {
  return cudaGetLastError();
}

// Save a library-owned runtime failure before calling this helper. Consuming
// the thread slot after the returned value is stable prevents an event,
// capture, allocation, or preload failure from poisoning a later enqueue.
// A successful or non-error status must not clear an unrelated slot.
__host__ __forceinline__ void cugeo_proj_cuda_consume_owned_runtime_error(
    cudaError_t saved_error) {
  if (saved_error != cudaSuccess && saved_error != cudaErrorNotReady)
    (void)cudaGetLastError();
}

#define CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED()       \
  do {                                                \
    const cudaError_t inherited_launch_error =        \
        cugeo_proj_cuda_launch_ready();                   \
    if (inherited_launch_error != cudaSuccess)         \
      return inherited_launch_error;                  \
  } while (false)

// The atomic update below reads and writes the aligned word that contains a
// partial byte, so bitmaps with partial bytes must span whole words.
constexpr size_t CUGEO_PROJ_BITMAP_WORD_BYTES = 4;

__host__ inline bool cugeo_proj_bitmap_word_round(size_t bytes, size_t *out) {
  const size_t remainder = bytes % CUGEO_PROJ_BITMAP_WORD_BYTES;
  if (remainder == 0) {
    *out = bytes;
    return true;
  }
  const size_t padding = CUGEO_PROJ_BITMAP_WORD_BYTES - remainder;
  if (bytes > SIZE_MAX - padding) return false;
  *out = bytes + padding;
  return true;
}

// A device output bitmap whose first or last byte is partial must contain the
// aligned word around that byte.
__host__ inline bool cugeo_proj_bitmap_words_in_extent(const cugeo_proj_bitmap *b,
                                                    size_t count) {
  if (b == nullptr || count == 0) return true;
  if (b->bit_offset > SIZE_MAX - count) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(b->data);
  const size_t end_bit = b->bit_offset + count;
  const size_t first = b->bit_offset / 8;
  const size_t last = (end_bit - 1) / 8;
  const auto word_fits = [&](size_t byte) {
    if (byte > UINTPTR_MAX - base) return false;
    const uintptr_t address = base + byte;
    const uintptr_t word = address - address % CUGEO_PROJ_BITMAP_WORD_BYTES;
    return word >= base &&
           word - base + CUGEO_PROJ_BITMAP_WORD_BYTES <= b->extent_bytes;
  };
  const bool partial_first = b->bit_offset % 8 != 0 || end_bit - first * 8 < 8;
  const bool partial_last = end_bit % 8 != 0;
  return (!partial_first || word_fits(first)) &&
         (!partial_last || word_fits(last));
}

#define CUGEO_PROJ_BITMAP_WORDS_MESSAGE                                          \
  "output validity has a partial byte whose aligned 4-byte word extends "    \
  "outside its extent; device output validity must span whole aligned words"

// Update a partial boundary byte through CUDA's byte-sized atomic abstraction.
// The compare/exchange loop preserves unrelated bits and makes disjoint masks
// commute across adjacent sliced calls on different streams. A fully selected
// byte belongs only to this slice and can use one ordinary store.
__device__ __forceinline__ void cugeo_proj_atomic_bitmap_update(
    const cugeo_proj_bitmap& bitmap, size_t byte, uint8_t selected,
    uint8_t values) {
  if (selected == UINT8_MAX) {
    bitmap.data[byte] = values;
    return;
  }
  cuda::atomic_ref<uint8_t, cuda::thread_scope_device> target(
      bitmap.data[byte]);
  uint8_t previous = target.load(cuda::memory_order_relaxed);
  uint8_t desired;
  do {
    desired = static_cast<uint8_t>((previous & ~selected) |
                                   (values & selected));
  } while (!target.compare_exchange_weak(previous, desired,
                                          cuda::memory_order_relaxed));
}
