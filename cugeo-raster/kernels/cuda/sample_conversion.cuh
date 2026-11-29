// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <cmath>
#include <cfloat>
#include <type_traits>

namespace cugeo_raster_samples {
__device__ inline double load(const void *source, uint32_t dtype) {
  switch (dtype) {
    case 1: return *static_cast<const uint8_t *>(source);
    case 2: return *static_cast<const uint16_t *>(source);
    case 3: return *static_cast<const int16_t *>(source);
    case 4: return *static_cast<const int32_t *>(source);
    case 5: return *static_cast<const float *>(source);
    case 6: return *static_cast<const double *>(source);
    default: __trap(); return 0.0;
  }
}

template <typename T>
__device__ inline T write_convert(double value) {
  if constexpr (std::is_integral_v<T>) {
    // The endpoints bound values whose truncation fits a signed 32-bit
    // integer, including negative fractional values just below INT32_MIN.
    const int32_t integer = (value > -2147483649.0 && value < 2147483648.0)
        ? __double2int_rz(value) : INT32_MIN;
    return static_cast<T>(integer);
  } else {
    return __double2float_rn(value);
  }
}

template <typename T>
__device__ inline T read_convert(double value) {
  if constexpr (std::is_integral_v<T>) {
    const double minimum = std::is_unsigned_v<T> ? 0.0 :
        (sizeof(T) == 2 ? -32768.0 : -2147483648.0);
    const double maximum = std::is_unsigned_v<T> ?
        (sizeof(T) == 1 ? 255.0 : 65535.0) :
        (sizeof(T) == 2 ? 32767.0 : 2147483647.0);
    if (isnan(value)) return 0;
    return static_cast<T>(round(fmin(maximum, fmax(minimum, value))));
  } else if constexpr (std::is_same_v<T, float>) {
    return fabs(value) > static_cast<double>(FLT_MAX) ?
        copysignf(CUDART_INF_F, static_cast<float>(value)) : __double2float_rn(value);
  } else {
    return value;
  }
}

template <typename T>
__device__ inline T convert(double value);

__device__ inline void read_store(void *destination, uint32_t dtype, double value) {
  switch (dtype) {
    case 1: *static_cast<uint8_t *>(destination) = read_convert<uint8_t>(value); break;
    case 2: *static_cast<uint16_t *>(destination) = read_convert<uint16_t>(value); break;
    case 3: *static_cast<int16_t *>(destination) = read_convert<int16_t>(value); break;
    case 4: *static_cast<int32_t *>(destination) = read_convert<int32_t>(value); break;
    case 5: *static_cast<float *>(destination) = read_convert<float>(value); break;
    case 6: *static_cast<double *>(destination) = read_convert<double>(value); break;
  }
}

template <>
__device__ inline uint8_t convert<uint8_t>(double value) {
  return static_cast<uint8_t>(__double2uint_rn(fmin(255.0, fmax(0.0, value))));
}

template <>
__device__ inline uint16_t convert<uint16_t>(double value) {
  return static_cast<uint16_t>(__double2uint_rn(fmin(65535.0, fmax(0.0, value))));
}

template <>
__device__ inline float convert<float>(double value) {
  return static_cast<float>(value);
}

}  // namespace cugeo_raster_samples
