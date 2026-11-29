// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Radix histogram and selection kernels of the quantile reducers. They use
// the helpers of composite_device.cuh.
#pragma once

#include "composite_device.cuh"

#include <cstddef>
#include <cstdint>

namespace {

template <typename T>
__device__ uint32_t radix_key(T value);

template <typename T>
__device__ bool radix_candidate_value(
    const CugeoRasterCompositeCudaRadixParams &params, size_t index, T *value) {
  if (params.candidate.key == nullptr) {
    *value = candidate_value<T>(params.candidate, params.width, index, 0);
    return finite_value(*value);
  }
  const double key = candidate_key(params.candidate, params.width, index);
  if (!isfinite(key)) return false;
  const T converted = static_cast<T>(key);
  if (static_cast<double>(converted) != key) return false;
  *value = converted;
  return finite_value(*value);
}

template <typename T>
__device__ void record_zero_witness(const CugeoRasterCompositeCudaState &, size_t,
                                    T) {}

template <>
__device__ void record_zero_witness<float>(
    const CugeoRasterCompositeCudaState &state, size_t index, float value) {
  if (state.radix_zero_witness != nullptr && value == 0.0f &&
      state.radix_zero_witness[index] == 0)
    state.radix_zero_witness[index] = signbit(value) ? 2 : 1;
}

template <>
__device__ uint32_t radix_key<uint8_t>(uint8_t value) {
  return value;
}

template <>
__device__ uint32_t radix_key<uint16_t>(uint16_t value) {
  return value;
}

template <>
__device__ uint32_t radix_key<float>(float value) {
  if (value == 0.0f) value = 0.0f;
  const uint32_t bits = __float_as_uint(value);
  return (bits & 0x80000000u) != 0 ? ~bits : bits ^ 0x80000000u;
}

template <typename T>
__global__ void radix_histogram_kernel(CugeoRasterCompositeCudaRadixParams params,
                                       size_t pixels) {
  if (params.validation_error != nullptr && *params.validation_error != 0) return;
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t bytes = bitmap_bytes(pixels);
  for (size_t byte_index = first; byte_index < bytes; byte_index += stride) {
    const size_t first_pixel = byte_index * 8;
    for (size_t lane = 0; lane < 8 && first_pixel + lane < pixels; ++lane) {
      const size_t index = first_pixel + lane;
      if (state_bit(params.state.numerical_failure, index)) continue;
      if (!declared_valid(params.candidate, index)) {
        retain_upstream_status(params.candidate, params.state, index);
        continue;
      }
      T value;
      if (!radix_candidate_value<T>(params, index, &value)) {
        mark_numerical_failure(params.state, index);
        continue;
      }
      if (params.first_pass != 0) {
        uint32_t updated_count;
        if (!next_count(params.state, index, &updated_count)) continue;
        record_zero_witness<T>(params.state, index, value);
      }
      const uint32_t encoded = radix_key(value);
      const uint32_t high_mask =
          params.shift >= 28
              ? 0u
              : ~((uint32_t{1} << (params.shift + 4)) - uint32_t{1});
      if ((encoded & high_mask) !=
          (params.state.radix_prefix[index] & high_mask))
        continue;
      const unsigned digit = (encoded >> params.shift) & 0xfu;
      uint32_t &counter = params.state.radix_counters[index * 16 + digit];
      if (counter == UINT32_MAX) {
        mark_numerical_failure(params.state, index);
        continue;
      }
      ++counter;
    }
  }
}

__global__ void radix_select_kernel(CugeoRasterCompositeCudaRadixParams params,
                                    size_t pixels) {
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t bytes = bitmap_bytes(pixels);
  for (size_t byte_index = first; byte_index < bytes; byte_index += stride) {
    const size_t first_pixel = byte_index * 8;
    for (size_t lane = 0; lane < 8 && first_pixel + lane < pixels; ++lane) {
      const size_t index = first_pixel + lane;
      auto *counters = params.state.radix_counters + index * 16;
      if (!state_bit(params.state.numerical_failure, index) &&
          params.state.count[index] != 0) {
        uint32_t rank = params.state.radix_rank[index];
        if (params.first_pass != 0)
          rank = static_cast<uint32_t>(floor(
              params.quantile *
              static_cast<double>(params.state.count[index] - 1)));
        uint64_t before = 0;
        unsigned selected = 16;
        for (unsigned digit = 0; digit < 16; ++digit) {
          const uint64_t end = before + counters[digit];
          if (static_cast<uint64_t>(rank) < end) {
            selected = digit;
            break;
          }
          before = end;
        }
        if (selected == 16) {
          mark_numerical_failure(params.state, index);
        } else {
          const uint32_t digit_mask = uint32_t{0xf} << params.shift;
          params.state.radix_prefix[index] =
              (params.state.radix_prefix[index] & ~digit_mask) |
              (static_cast<uint32_t>(selected) << params.shift);
          params.state.radix_rank[index] =
              rank - static_cast<uint32_t>(before);
        }
      }
      for (unsigned digit = 0; digit < 16; ++digit) counters[digit] = 0;
    }
  }
}

}  // namespace
