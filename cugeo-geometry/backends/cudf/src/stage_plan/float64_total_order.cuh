// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// PostgreSQL's float8 total order as INT64 keys: NaN equals NaN and sorts
// above every number, -0 equals +0 (float8_cmp_internal).

#include <cstdint>
#include <cstring>

namespace cugeo::geometry::cudf::detail::stage {

// INT64_MAX: flips the magnitude bits of negative values; also the NaN key.
inline constexpr std::int64_t kFloat64OrderFlip = 0x7fffffffffffffffLL;
inline constexpr std::int64_t kFloat64NanKey = kFloat64OrderFlip;

__host__ __device__ inline std::int64_t float64_order_key(double value) {
  if (value != value) return kFloat64NanKey;
  if (value == 0.0) return 0;
#ifdef __CUDA_ARCH__
  auto bits = static_cast<std::int64_t>(__double_as_longlong(value));
#else
  std::int64_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
#endif
  // Negative doubles order in reverse of their magnitude bits.
  return bits < 0 ? bits ^ kFloat64OrderFlip : bits;
}

__host__ __device__ inline double float64_from_order_key(std::int64_t key) {
  if (key == kFloat64NanKey) {
#ifdef __CUDA_ARCH__
    return __longlong_as_double(0x7ff8000000000000LL);
#else
    double nan{};
    std::int64_t const quiet = 0x7ff8000000000000LL;
    std::memcpy(&nan, &quiet, sizeof(nan));
    return nan;
#endif
  }
  auto const bits = key < 0 ? key ^ kFloat64OrderFlip : key;
#ifdef __CUDA_ARCH__
  return __longlong_as_double(static_cast<long long>(bits));
#else
  double value{};
  std::memcpy(&value, &bits, sizeof(value));
  return value;
#endif
}

// Sort -0 before +0. Put NaN opposite the desired extreme so it is
// selected only when all inputs are NaN.
__host__ __device__ inline std::int64_t float64_bound_key(double value, bool maximum) {
  if (value != value) return maximum ? -kFloat64OrderFlip - 1 : kFloat64OrderFlip;
#ifdef __CUDA_ARCH__
  auto bits = static_cast<std::int64_t>(__double_as_longlong(value));
#else
  std::int64_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
#endif
  return bits < 0 ? bits ^ kFloat64OrderFlip : bits;
}

__host__ __device__ inline double float64_from_bound_key(std::int64_t key) {
  if (key == kFloat64OrderFlip || key == -kFloat64OrderFlip - 1) {
    return float64_from_order_key(kFloat64NanKey);
  }
  return float64_from_order_key(key);
}

}
