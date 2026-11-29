// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "point_axis_threshold.cuh"
#include "point_threshold_numeric.cuh"
#include "point_threshold_ellipsoid.cuh"

namespace cugeo_geometry_cuda::geography {
namespace threshold {

static __device__ __noinline__ PointWithin sphere(Point a, Point b, double radius) {
  const Ball maximum = sphere_maximum();
  const auto saturated = sign(subtract(exact(radius), maximum));
  if (saturated == PointWithin::within) return PointWithin::within;
  if (saturated == PointWithin::refine) return PointWithin::refine;
  const bool complement = radius > maximum.center.hi * 0.5;
  const Ball longitude = wrapped_longitude(a, b);
  const Ball span = complement ? subtract(exact(180), longitude) : longitude;
  const Ball latitude{num::two_sum(a.latitude, complement ? b.latitude : -b.latitude), 0};
  const Ball remaining = complement ? subtract(maximum, exact(radius)) : exact(radius);
  const int exponent = comparison_scale(latitude, span, complement ? remaining.center.hi : radius);
  const Ball angle = multiply(remaining, sphere_inverse_diameter());
  const Ball allowed = square(multiply(multiply(scale(remaining, exponent), sphere_inverse_diameter()), sinc(angle)));
  const Ball observed = add(square(sine_degrees(latitude, exponent)),
      multiply(multiply(latitude_cosine(a.latitude), latitude_cosine(b.latitude)),
               square(sine_degrees(span, exponent))));
  return sign(complement ? subtract(observed, allowed) : subtract(allowed, observed));
}

__device__ inline PointWithin axis(Point a, Point b, double radius, bool sphere) {
  const bool meridian = sphere &&
      (a.longitude == b.longitude || (fabs(a.longitude) == 180 && fabs(b.longitude) == 180) ||
       fabs(a.latitude) == 90 || fabs(b.latitude) == 90);
  if (!meridian && (a.latitude != 0 || b.latitude != 0)) return PointWithin::refine;
  const DD separation = meridian ? num::two_sum(a.latitude, -b.latitude)
                                : num::two_sum(a.longitude, -b.longitude);
  if (separation.lo != 0) return PointWithin::refine;
  double degrees = fabs(separation.hi);
  if (degrees > 180) degrees = 360 - degrees;
  if (!sphere && degrees > axis_threshold::equator_limit) return PointWithin::refine;
  return axis_threshold::within(degrees, radius, sphere) ? PointWithin::within : PointWithin::outside;
}

}  // namespace threshold

/** Compare mathematical WGS84 distance <= finite nonnegative radius in meters.
 * Inputs are finite normalized longitude/latitude degrees. The caller owns
 * NULL, mode, CRS, EMPTY and nonfinite/negative radius guards. `refine` carries
 * no Boolean answer: the owning driver must retain the row for certification.
 * No allocation, host fallback, or change to the published Distance occurs.
 */
__device__ inline PointWithin point_within(Point a, Point b, double radius, bool sphere) {
  const bool identical = a.latitude == b.latitude &&
      (a.longitude == b.longitude || fabs(a.latitude) == 90 ||
       (fabs(a.longitude) == 180 && fabs(b.longitude) == 180));
  if (identical) return PointWithin::within;
  if (radius == 0) return PointWithin::outside;
  if (sphere) {
    const auto certified = threshold::sphere(a, b, radius);
    return certified == PointWithin::refine ? threshold::axis(a, b, radius, true) : certified;
  }
  const auto axis = threshold::axis(a, b, radius, false);
  if (axis != PointWithin::refine) return axis;
  // Geodetic line elements lie between .99 and 1.01 times the mean sphere's.
  if (radius >= 21000000) return PointWithin::within;
  const double inner = __ddiv_rd(__dmul_rd(radius, 100.), 101.);
  if (inner > 0 && threshold::sphere(a, b, inner) == PointWithin::within)
    return PointWithin::within;
  const double outer = __ddiv_ru(__dmul_ru(radius, 100.), 99.);
  if (threshold::sphere(a, b, outer) == PointWithin::outside) return PointWithin::outside;
  const auto analytic = threshold::ellipsoid_analytic(a, b, radius);
  if (analytic != PointWithin::refine) return analytic;
  const auto local = threshold::ellipsoid_local(a, b, radius);
  if (local != PointWithin::refine) return local;
  return threshold::ellipsoid_general(a, b, radius);
}

}  // namespace cugeo_geometry_cuda::geography
