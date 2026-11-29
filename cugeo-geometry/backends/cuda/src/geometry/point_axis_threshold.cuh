// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

namespace cugeo_geometry_cuda::geography::axis_threshold {

struct Words { unsigned long long value[6]; };
struct Binary { unsigned long long mantissa; int exponent; };

// Fixed-point floors of meters per degree at scale 2^256. The fixture proves
// that no ratio of two positive binary64 values lies in either enclosure.
__device__ inline Words sphere_lower() {
  return {{0x4dd234ddc8dba0e5ull, 0x84d53982f3515829ull, 0x685ade6e8b17e673ull,
           0x14697d230a1f7a35ull, 0x1b25bull}};
}
__device__ inline Words equator_lower() {
  return {{0xf0339cdc29eb96d0ull, 0x2c753d8735ad671eull, 0x24e92fd2c999cb6cull,
           0x7da4a0c3175fa24eull, 0x1b2d7ull}};
}
constexpr double equator_limit = 0x1.66cb0145a8485p+7;

__device__ inline Binary binary(double value) {
  const auto raw = static_cast<unsigned long long>(__double_as_longlong(value));
  const auto exponent = static_cast<int>((raw >> 52) & 2047u);
  const auto fraction = raw & 0xfffffffffffffull;
  return {fraction | (exponent ? 1ull << 52 : 0), exponent ? exponent - 1075 : -1074};
}

__device__ inline Words multiply(Words value, unsigned long long factor) {
  unsigned long long carry = 0;
  #pragma unroll
  for (auto& word : value.value) {
    const auto low = word * factor;
    const auto high = __umul64hi(word, factor);
    word = low + carry;
    carry = high + (word < low);
  }
  return value;
}

__device__ inline bool less_than_radius(Words value, int exponent, Binary radius) {
  int high = 5;
  while (high > 0 && value.value[high] == 0) --high;
  const int shift = __clzll(value.value[high]);
  const int radius_shift = __clzll(radius.mantissa);
  const int top = exponent + 64 * high - shift;
  const int radius_top = radius.exponent - radius_shift;
  if (top != radius_top) return top < radius_top;
  auto lead = value.value[high] << shift;
  if (high > 0 && shift > 0) lead |= value.value[high - 1] >> (64 - shift);
  return lead < (radius.mantissa << radius_shift);
}

// Compare a positive exact degree separation with a positive finite radius.
// The caller establishes that the minimizing path follows the given axis.
__device__ inline bool within(double degrees, double radius, bool sphere) {
  const auto angle = binary(degrees);
  const auto lower = multiply(sphere ? sphere_lower() : equator_lower(), angle.mantissa);
  return less_than_radius(lower, angle.exponent - 256, binary(radius));
}

}  // namespace cugeo_geometry_cuda::geography::axis_threshold
