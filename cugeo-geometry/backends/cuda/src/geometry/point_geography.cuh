// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// WGS84 inverse distance in meters for normalized finite longitude/latitude
// degrees; independent auxiliary-sphere integrals and stable half angles.
// Numerical contract and derivation: contracts/point-geography.md.

#include <cuda_runtime.h>
#include <cmath>

namespace cugeo_geometry_cuda::geography {

constexpr double pi = 3.1415926535897932384626433832795;
constexpr double degrees_to_radians = pi / 180;
constexpr double major = 6378137;
constexpr double flattening = 1 / 298.257223563;
constexpr double eccentricity_squared = flattening * (2 - flattening);
constexpr double mean_radius = major * (1 - flattening / 3);
constexpr double diagonal = 0.70710678118654752440;

struct Point { double longitude, latitude; };
struct Trig { double sine, cosine; };

__host__ __device__ inline constexpr double choose(int n, int k) {
  double value = 1;
  for (int i = 1; i <= k; ++i) {
    value = value * (n + 1 - i) / i;
  }
  return value;
}

struct Series { double terms[7]{}; };

__host__ __device__ inline constexpr Series make_series(bool longitude) {
  double sqrt_terms[8] = {1, -.5};
  for (int degree = 2; degree < 8; ++degree) {
    sqrt_terms[degree] = sqrt_terms[degree - 1] * (degree - 1.5) / degree;
  }
  Series series;
  double power = 1;
  for (int i = 0; i < 7; ++i) {
    double scale = power * (longitude ? -sqrt_terms[i + 1] : sqrt_terms[i]);
    for (int j = 0; j <= i; ++j) {
      series.terms[j] += scale * choose(i, j) * (j % 2 == 0 ? 1 : -1);
    }
    power *= eccentricity_squared;
  }
  return series;
}

__device__ inline double integrate(double cos_alpha_squared, Trig from, Trig to, double width, bool longitude) {
  constexpr Series difference = make_series(true);
  constexpr Series distance = make_series(false);
  double moment = width;
  double left_boundary = from.sine * from.cosine;
  double right_boundary = to.sine * to.cosine;
  double left_sine_squared = from.sine * from.sine;
  double right_sine_squared = to.sine * to.sine;
  double power = cos_alpha_squared;
  double total = (longitude ? difference.terms[0] : distance.terms[0]) * moment;
  #pragma unroll
  for (int j = 1; j <= 6; ++j) {
    moment = fma(2. * j - 1, moment, left_boundary - right_boundary) / (2 * j);
    total = fma((longitude ? difference.terms[j] : distance.terms[j]) * power, moment, total);
    left_boundary *= left_sine_squared;
    right_boundary *= right_sine_squared;
    power *= cos_alpha_squared;
  }
  return total;
}

__device__ inline Trig reduced(double latitude) {
  // This projection moves each WGS84 endpoint by less than 1e-10 meter.
  if (fabs(latitude) < 0x1p-50) return {copysign(0., latitude), 1};
  if (fabs(latitude) == 90) return {copysign(1., latitude), 0};
  double sine, cosine;
  sincospi(latitude / 180, &sine, &cosine);
  sine *= 1 - flattening;
  double scale = hypot(sine, cosine);
  return {sine / scale, cosine / scale};
}

struct InverseParameters { Trig from, to; double latitude_square_difference; };
struct Arc { Trig from, to; double width, cos_alpha_squared, longitude; };

__device__ inline Arc auxiliary_arc(InverseParameters parameters, Trig azimuth) {
  double sin_alpha = azimuth.sine * parameters.from.cosine;
  double c1 = azimuth.cosine * parameters.from.cosine;
  double c2 = sqrt(fmax(0., fma(c1, c1, parameters.latitude_square_difference)));
  double scale = hypot(parameters.from.sine, c1);
  Trig from{-0., -1.}, to{0., 1.};
  double width = pi;
  double longitude = pi;
  if (scale != 0) {
    from = {parameters.from.sine / scale, c1 / scale};
    to = {parameters.to.sine / scale, c2 / scale};
    double cross = fmax(0., from.cosine * to.sine - from.sine * to.cosine);
    double cosine_product = from.cosine * to.cosine;
    double sine_product = from.sine * to.sine;
    width = atan2(cross, cosine_product + sine_product);
    longitude = atan2(sin_alpha * cross, fma(sin_alpha * sin_alpha, sine_product, cosine_product));
  }
  double squared = scale * scale;
  if (sin_alpha != 0) {
    longitude -= eccentricity_squared * sin_alpha * integrate(squared, from, to, width, true);
  }
  return {from, to, width, squared, longitude};
}

__device__ inline Trig azimuth_at(int octant, double parameter) {
  double large = sqrt(fma(-parameter, parameter, 1.));
  switch (octant) {
    case 0: return {parameter, large};
    case 1: return {large, parameter};
    case 2: return {large, -parameter};
    default: return {parameter, -large};
  }
}

__device__ inline double spheroidal(Point left, Point right, double longitude_degrees, Trig* seed = nullptr) {
  if (fabs(left.latitude) < fabs(right.latitude)) {
    double old_left = left.latitude;
    left.latitude = right.latitude;
    right.latitude = old_left;
  }
  if (left.latitude > 0) {
    left.latitude = -left.latitude;
    right.latitude = -right.latitude;
  }
  Trig from = reduced(left.latitude);
  Trig to = reduced(right.latitude);
  double lambda = from.cosine == 0 ? 0 : longitude_degrees * degrees_to_radians;
  bool equator = from.sine == 0 && to.sine == 0;
  if (equator && lambda <= pi * (1 - flattening)) {
    if (seed) *seed = {1, 0};
    return major * lambda;
  }
  double from_magnitude = fabs(from.sine), to_magnitude = fabs(to.sine);
  double latitude_square_difference = from.cosine < from_magnitude
      ? (to.cosine - from.cosine) * (to.cosine + from.cosine)
      : (from_magnitude - to_magnitude) * (from_magnitude + to_magnitude);
  InverseParameters parameters{from, to, latitude_square_difference};
  Trig azimuth{0, lambda == pi ? -1. : 1.};
  if (lambda != 0 && lambda != pi) {
    Trig boundaries[] = {{diagonal, diagonal}, {1, 0}, {diagonal, -diagonal}};
    int octant = equator ? 2 : 0;
    while (octant < 3 && auxiliary_arc(parameters, boundaries[octant]).longitude < lambda) ++octant;
    unsigned long long lo = 0, hi = __double_as_longlong(diagonal);
    const bool increasing = octant % 2 == 0;
    while (hi - lo > 1) {
      const auto mid = lo + (hi - lo) / 2;
      const double parameter = __longlong_as_double(mid);
      const bool below = auxiliary_arc(parameters, azimuth_at(octant, parameter)).longitude < lambda;
      if (below == increasing) lo = mid;
      else hi = mid;
    }
    azimuth = azimuth_at(octant, __longlong_as_double(lo));
  }
  if (seed) *seed = azimuth;
  Arc arc = auxiliary_arc(parameters, azimuth);
  return major * integrate(arc.cos_alpha_squared, arc.from, arc.to, arc.width, false);
}

__device__ inline double spherical(Point left, Point right, double longitude_degrees) {
  double cosines = sqrt(fmax(0., cospi(left.latitude / 180) * cospi(right.latitude / 180)));
  double sine, cosine;
  sincospi(longitude_degrees / 360, &sine, &cosine);
  double near = hypot(sinpi((right.latitude - left.latitude) / 360), cosines * sine);
  double far = hypot(sinpi((right.latitude + left.latitude) / 360), cosines * cosine);
  return 2 * mean_radius * atan2(near, far);
}

__device__ inline bool normalized(Point point) {
  return isfinite(point.longitude) && isfinite(point.latitude) &&
         fabs(point.longitude) <= 180 && fabs(point.latitude) <= 90;
}

__device__ inline double distance(Point left, Point right, bool sphere) {
  double longitude = fabs(remainder(right.longitude - left.longitude, 360.));
  return sphere ? spherical(left, right, longitude) : spheroidal(left, right, longitude);
}

}  // namespace cugeo_geometry_cuda::geography
