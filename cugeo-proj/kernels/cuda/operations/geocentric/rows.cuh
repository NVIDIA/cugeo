// SPDX-FileCopyrightText: Copyright (c) 2016, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The inverse conversion is adapted from the geodetic routine of PROJ's
// cart.cpp; see THIRD_PARTY_NOTICES.md.

// WGS 84 geographic/geocentric device row functions: buffer access and the
// forward and inverse EPSG:9602 conversions.
//
// The inverse preserves the selected cart operation's closed-form latitude
// and normalized direction components for height recovery.
#pragma once

#include "cugeo/proj/geocentric.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

enum class GeocentricNormalization : uint32_t {
  kDirectDivision = 0,
  kReciprocalMultiplication = 1,
};
static_assert(sizeof(GeocentricNormalization) == sizeof(uint32_t));

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;

__device__ __forceinline__ double load64(const cugeo_proj_buffer &buffer,
                                         size_t row) {
  return *reinterpret_cast<const double *>(
      static_cast<const uint8_t *>(buffer.data) + buffer.offset_bytes +
      row * buffer.stride_bytes);
}

__device__ __forceinline__ void store64(const cugeo_proj_buffer &buffer,
                                        size_t row, double value) {
  *reinterpret_cast<double *>(static_cast<uint8_t *>(buffer.data) +
                              buffer.offset_bytes +
                              row * buffer.stride_bytes) = value;
}

__device__ __forceinline__ bool valid_at(const cugeo_proj_bitmap *bitmap,
                                         size_t row) {
  if (bitmap == nullptr) return true;
  const size_t bit = bitmap->bit_offset + row;
  return ((bitmap->data[bit / 8] >> (bit % 8)) & 1) != 0;
}

__device__ __forceinline__ void status_at(
    const cugeo_proj_status_buffer &status, size_t row, uint8_t value) {
  status.data[status.offset_bytes + row * status.stride_bytes] = value;
}

__device__ bool geographic_to_geocentric(
    const cugeo_proj_geocentric_plan_v1 &plan, double longitude_degrees,
    double latitude_degrees, double height, double *x, double *y, double *z) {
  const double longitude = longitude_degrees * kDegreesToRadians;
  const double latitude = latitude_degrees * kDegreesToRadians;
  double sin_latitude, cos_latitude, sin_longitude, cos_longitude;
  sincos(latitude, &sin_latitude, &cos_latitude);
  sincos(longitude, &sin_longitude, &cos_longitude);
  const double denominator =
      fma(-plan.eccentricity_squared, sin_latitude * sin_latitude, 1.0);
  if (!(denominator > 0.0) || !isfinite(denominator)) return false;
  const double prime_vertical_radius =
      plan.semi_major_metres / sqrt(denominator);
  *x = (prime_vertical_radius + height) * cos_latitude * cos_longitude;
  *y = (prime_vertical_radius + height) * cos_latitude * sin_longitude;
  *z = (fma(-plan.eccentricity_squared, prime_vertical_radius,
            prime_vertical_radius) +
        height) *
       sin_latitude;
  return isfinite(*x) && isfinite(*y) && isfinite(*z);
}

__device__ bool geocentric_to_geographic(
    const cugeo_proj_geocentric_plan_v1 &plan, double x, double y, double z,
    double *longitude_degrees, double *latitude_degrees, double *height,
    double polar_semi_minor_metres, double polar_height_offset_metres,
    GeocentricNormalization normalization) {
  const double reciprocal_a = 1.0 / plan.semi_major_metres;
  const bool divide = normalization == GeocentricNormalization::kDirectDivision;
  const double x_div_a = divide ? x / plan.semi_major_metres : x * reciprocal_a;
  const double y_div_a = divide ? y / plan.semi_major_metres : y * reciprocal_a;
  const double z_div_a = divide ? z / plan.semi_major_metres : z * reciprocal_a;
  const double p_div_a = sqrt(x_div_a * x_div_a + y_div_a * y_div_a);
  if (!isfinite(p_div_a) || !isfinite(z_div_a) ||
      (p_div_a == 0.0 && z_div_a == 0.0)) {
    return false;
  }
  const double b_div_a = sqrt(1.0 - plan.eccentricity_squared);
  const double norm = hypot(z_div_a, p_div_a * b_div_a);
  double cosine_beta = 1.0;
  double sine_beta = 0.0;
  if (norm != 0.0) {
    cosine_beta = p_div_a * b_div_a / norm;
    sine_beta = z_div_a / norm;
  }
  const double second_eccentricity_squared =
      plan.eccentricity_squared / (1.0 - plan.eccentricity_squared);
  const double latitude_numerator =
      z_div_a + second_eccentricity_squared * b_div_a * sine_beta *
                    sine_beta * sine_beta;
  const double latitude_denominator =
      p_div_a - plan.eccentricity_squared * cosine_beta * cosine_beta *
                    cosine_beta;
  const double latitude_norm =
      hypot(latitude_numerator, latitude_denominator);
  double cos_latitude = 1.0;
  double sin_latitude = 0.0;
  if (latitude_norm != 0.0) {
    cos_latitude = latitude_denominator / latitude_norm;
    sin_latitude = latitude_numerator / latitude_norm;
  }
  double latitude;
  if (latitude_denominator <= 0.0) {
    latitude = copysign(0.5 * kPi, z);
    cos_latitude = 0.0;
    sin_latitude = copysign(1.0, z);
  } else {
    latitude = atan(latitude_numerator / latitude_denominator);
  }
  const double longitude = atan2(y_div_a, x_div_a);

  if (fabs(cos_latitude) < 1.0e-8) {
    *height = (fabs(z) - polar_semi_minor_metres) + polar_height_offset_metres;
  } else if (cos_latitude < 1.0e-6) {
    const double cos_squared = cos_latitude * cos_latitude;
    const double sin_squared = sin_latitude * sin_latitude;
    const double b_squared = b_div_a * b_div_a;
    const double radius =
        plan.semi_major_metres *
        sqrt((cos_squared + b_squared * b_squared * sin_squared) /
             (cos_squared + b_squared * sin_squared));
    *height = fabs(z) - radius;
  } else {
    const double prime_vertical_radius =
        plan.semi_major_metres /
        sqrt(1.0 - plan.eccentricity_squared * sin_latitude * sin_latitude);
    *height = plan.semi_major_metres * p_div_a / cos_latitude -
              prime_vertical_radius;
  }
  *longitude_degrees = longitude * kRadiansToDegrees;
  *latitude_degrees = latitude * kRadiansToDegrees;
  return isfinite(*longitude_degrees) && isfinite(*latitude_degrees) &&
         isfinite(*height);
}

}  // namespace
