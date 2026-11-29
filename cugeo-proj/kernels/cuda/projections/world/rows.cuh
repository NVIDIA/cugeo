// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// World projection outline normalization and forward and inverse row
// functions. world.cu includes this header after solvers.cuh and its own
// constants, parameter structures, and domain helpers, which it uses.
//
// The projection formulas are based on standard PROJ formulations.
// Modified for cugeo-proj's prepared parameters, strided buffers, validity,
// row-status, strict outline, in-place, caller-stream, and residual contracts.
// Licensed under Apache-2.0; see THIRD_PARTY_NOTICES.md.
#pragma once

#include "../../common/qualification_telemetry.cuh"
#include "../../common/runtime.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ bool normalize_y_with_strict_outline(
    double y, double normalized_limit, const WorldParameters& p,
    double* normalized_y) {
  double value = (y - p.y0) * p.inverse_a;
  const double guard = 8.0 * DBL_EPSILON * (1.0 + normalized_limit);
  if (fabs(value) > normalized_limit - guard) {
    const double lower = fma(-p.a, normalized_limit, p.y0);
    const double upper = fma(p.a, normalized_limit, p.y0);
    if (y < lower || y > upper) return false;
    value = y == lower   ? -normalized_limit
            : y == upper ? normalized_limit
                         : fmin(fmax(value, -normalized_limit),
                                normalized_limit);
  }
  *normalized_y = value;
  return isfinite(value);
}

__device__ __forceinline__ bool normalize_x_with_strict_outline(
    double x, double normalized_limit, const WorldParameters& p,
    double* normalized_x) {
  double value = (x - p.x0) * p.inverse_a;
  const double guard = 8.0 * DBL_EPSILON * (1.0 + normalized_limit);
  if (fabs(value) > normalized_limit - guard) {
    const double lower = fma(-p.a, normalized_limit, p.x0);
    const double upper = fma(p.a, normalized_limit, p.x0);
    if (x < lower || x > upper) return false;
    value = x == lower   ? -normalized_limit
            : x == upper ? normalized_limit
                         : fmin(fmax(value, -normalized_limit),
                                normalized_limit);
  }
  *normalized_x = value;
  return isfinite(value);
}

template <uint32_t Method, bool CanonicalGeographic>
__device__ __forceinline__ RowResult forward_row(
    double lon, double lat, const WorldParameters& p, double* out_x,
    double* out_y) {
  if constexpr (CanonicalGeographic) {
    if (fabs(lon) > 180.0 || fabs(lat) > 90.0) {
      return static_cast<RowResult>(cugeo_proj_geographic_bound_status(lon, lat));
    }
  } else if (!geographic_domain(lon, lat, p)) {
    return static_cast<RowResult>(cugeo_proj_geographic_bound_status(lon, lat));
  }

  const double lam = normalized_delta_longitude(lon, p.lam0);
  const double phi = lat * kDegreesToRadians;
  const double magnitude = fabs(lat) == 90.0 ? kHalfPi : fabs(phi);
  double x_normalized;
  double y_normalized;
  double x_scale;

  if constexpr (Method == kCudaEqualEarth) {
    const double q = magnitude == kHalfPi
                         ? p.qp
                         : authalic_q(sin(magnitude), p.e, p.es);
    const double theta =
        magnitude == kHalfPi
            ? kEqualEarthThetaLimit
            : fmin(asin(fmin(fmax(kSqrt3Over2 * q / p.qp, 0.0),
                             kSqrt3Over2)),
                   kEqualEarthThetaLimit);
    const double derivative = equal_earth_derivative(theta);
    x_scale = p.rqda * kTwoOverSqrt3 * cos(theta) / derivative;
    y_normalized = p.rqda * equal_earth_polynomial(theta);
  } else if constexpr (Method == kCudaMollweide) {
    double angle;
    if (!solve_mollweide_angle(magnitude, fabs(lat), &angle)) {
      return RowResult::kNumericalFailure;
    }
    double sine_theta;
    double cosine_theta;
    if (fabs(lat) == 90.0) {
      sine_theta = 1.0;
      cosine_theta = 0.0;
    } else if (fabs(lat) > 85.0) {
      double sine_u;
      double cosine_u;
      sincos(angle, &sine_u, &cosine_u);
      sine_theta = cosine_u;
      cosine_theta = sine_u;
    } else {
      sincos(angle, &sine_theta, &cosine_theta);
    }
    x_scale = kMollweideX * cosine_theta;
    y_normalized = kSqrt2 * sine_theta;
  } else if constexpr (Method == kCudaEckert4) {
    double theta;
    bool fallback;
    if (!solve_eckert4_theta(magnitude, &theta, &fallback)) {
      return RowResult::kNumericalFailure;
    }
    double sine_theta;
    double cosine_theta;
    if (fallback) {
      sine_theta = 1.0;
      cosine_theta = 0.0;
    } else {
      sincos(theta, &sine_theta, &cosine_theta);
    }
    x_scale = kEckert4X * (1.0 + cosine_theta);
    y_normalized = kEckert4Y * sine_theta;
  } else if constexpr (Method == kCudaEckert6) {
    double theta;
    double sine_theta;
    double cosine_theta;
    if (!solve_eckert6_theta(magnitude, &theta, &sine_theta,
                             &cosine_theta)) {
      return RowResult::kNumericalFailure;
    }
    x_scale = kEckert6X * (1.0 + cosine_theta);
    y_normalized = kEckert6Y * theta;
  } else {
    x_scale = natural_x_scale(magnitude);
    y_normalized = natural_y(magnitude);
  }

  x_normalized = lam * x_scale;
  y_normalized = copysign(y_normalized, phi);
  if constexpr (Method == kCudaMollweide) {
    // At the immediately adjacent binary64 latitude, sin(theta) can already
    // round to the exact pole.  Preserve the meaningful easting and move the
    // northing one representable value inward; this is a nanometre-scale
    // change and keeps the finite projected pair inside the strict ellipse.
    if (magnitude != kHalfPi && fabs(y_normalized) == kSqrt2) {
      y_normalized = copysign(nextafter(kSqrt2, 0.0), y_normalized);
    }
  }
  if (kPi - fabs(lam) <= 2.0 * DBL_EPSILON * kPi &&
      x_normalized != 0.0) {
    // Forward and inverse recover the curved outline through different
    // transcendental paths.  Keep accepted antimeridian rows a small
    // binary64 margin inside it so a forward result is always accepted by the
    // strict inverse.  The largest displacement is below one micrometre.
    x_normalized *= 1.0 - 64.0 * DBL_EPSILON;
  }
  const double x = fma(p.a, x_normalized, p.x0);
  const double y = fma(p.a, y_normalized, p.y0);
  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

template <uint32_t Method, bool CanonicalGeographic>
__device__ __forceinline__ RowResult inverse_row(
    double x, double y, const WorldParameters& p, double* out_lon,
    double* out_lat) {
  if constexpr (!CanonicalGeographic) {
    if (!selected_projected_domain(x, y, p)) return RowResult::kOutsideLimits;
  }

  double y_limit;
  if constexpr (Method == kCudaEqualEarth) {
    y_limit = p.rqda * equal_earth_polynomial(kEqualEarthThetaLimit);
  } else if constexpr (Method == kCudaMollweide) {
    y_limit = kSqrt2;
  } else if constexpr (Method == kCudaEckert4) {
    y_limit = kEckert4Y;
  } else if constexpr (Method == kCudaEckert6) {
    y_limit = kEckert6Y * kHalfPi;
  } else {
    y_limit = natural_y(kHalfPi);
  }

  double cy;
  if (!normalize_y_with_strict_outline(y, y_limit, p, &cy)) {
    return RowResult::kOutsideLimits;
  }
  const double y_magnitude = fabs(cy);
  double phi_magnitude;
  double x_scale;
  double cx;
  double output_latitude_degrees = NAN;
  double outline_x_scale = NAN;

  if constexpr (Method == kCudaEqualEarth) {
    double theta;
    if (y_magnitude == y_limit) {
      theta = kEqualEarthThetaLimit;
    } else if (!solve_equal_earth_theta(y_magnitude / p.rqda, &theta)) {
      return RowResult::kNumericalFailure;
    }
    if (!solve_authalic_latitude(theta, p, &phi_magnitude)) {
      return RowResult::kNumericalFailure;
    }
    const double derivative = equal_earth_derivative(theta);
    x_scale = p.rqda * kTwoOverSqrt3 * cos(theta) / derivative;
  } else if constexpr (Method == kCudaMollweide) {
    if (y_magnitude < kMollweideInverseDeficitThreshold) {
      const double sine_theta = y_magnitude / kSqrt2;
      const double theta = asin(sine_theta);
      // This lane is bounded strictly below |sin(theta)| == 1, so its cosine
      // radicand is positive without an additional clamp. Fuse theta+s*c to
      // shorten the common path while retaining one correctly rounded sum.
      const double cosine_theta =
          sqrt(fma(-sine_theta, sine_theta, 1.0));
      const double argument =
          (2.0 / kPi) * fma(sine_theta, cosine_theta, theta);
      phi_magnitude = asin(fmin(fmax(argument, 0.0), 1.0));
      x_scale = kMollweideX * cosine_theta;
    } else {
      // Keep the pole reconstruction and its strict public-coordinate checks
      // off the ordinary inverse lane. They are only needed inside the polar
      // cap, while representative world workloads stay below this threshold.
      const double pole_sign = copysign(1.0, cy);
      const double pole_y =
          fma(p.a, pole_sign * y_limit,
              fma(p.a, pole_sign * kSqrt2Low, p.y0));
      if (y == pole_y) {
        if (x != p.x0) return RowResult::kOutsideLimits;
        cx = 0.0;
        phi_magnitude = kHalfPi;
        x_scale = 0.0;
      } else {
        // Recover u=pi/2-theta from 1-cos(u), then recover the geographic
        // polar distance from 1-sin(phi).  The direct asin forms lose the
        // small deficits and amplify a few ulps into micrometres near a pole.
        // Form the northing deficit in projected metres first: multiplying by
        // inverse_a before subtracting can round an adjacent interior y to the
        // exact normalized pole and incorrectly reject its nonzero easting.
        // Include the product residual hidden when the mathematical endpoint
        // a*sqrt(2) is rounded into the public binary64 pole ordinate. The
        // low part also corrects the rounded kSqrt2 constant itself; omitting
        // it changes the recovered longitude by micrometres at the pole.
        const double endpoint_roundoff =
            fma(p.a, y_limit, -fabs(pole_y - p.y0)) + p.a * kSqrt2Low;
        const double normalized_deficit =
            (fabs(pole_y - y) + endpoint_roundoff) * p.inverse_a;
        if (!(normalized_deficit > 0.0)) {
          return RowResult::kNumericalFailure;
        }
        const double u =
            2.0 * asin(sqrt(0.5 * normalized_deficit / kSqrt2));
        const double equation_deficit = mollweide_equation_deficit(u);
        const double polar_distance =
            2.0 * asin(sqrt(0.5 * equation_deficit / kPi));
        phi_magnitude = kHalfPi - polar_distance;
        // The public inverse returns latitude in degrees.  Reconstruct the
        // scale from that representable result so a subsequent public forward
        // maps its longitude back to the input easting within the metre-space
        // residual budget.  Near a pole, using the pre-rounding u here can
        // amplify one output-latitude ulp into several micrometres of easting.
        output_latitude_degrees =
            90.0 - polar_distance * kRadiansToDegrees;
        const double represented_half_distance =
            0.5 * (90.0 - output_latitude_degrees) * kDegreesToRadians;
        const double represented_sine = sin(represented_half_distance);
        const double represented_target =
            2.0 * kPi * represented_sine * represented_sine;
        const double sine_u = sin(u);
        const double represented_u =
            u - (equation_deficit - represented_target) /
                    (4.0 * sine_u * sine_u);
        if (!isfinite(represented_u) || represented_u <= 0.0) {
          return RowResult::kNumericalFailure;
        }
        x_scale = kMollweideX * sin(represented_u);
      }
    }
  } else if constexpr (Method == kCudaEckert4) {
    double sine_theta, cosine_theta;
    double theta;
    if (y_magnitude == y_limit) {
      theta = kHalfPi;
      sine_theta = 1.0;
      cosine_theta = 0.0;
      phi_magnitude = kHalfPi;
    } else if (y_magnitude > kEckert4InversePolarYThreshold) {
      // Recover both angular deficits from the distance to the representable
      // polar ordinate. The direct pair of asin calls loses enough bits here
      // to produce tens of micrometres of projected residual.
      const double theta_deficit_ratio =
          fmax((kEckert4Y - y_magnitude) / kEckert4Y, 0.0);
      cosine_theta =
          sqrt(theta_deficit_ratio * (2.0 - theta_deficit_ratio));
      sine_theta = 1.0 - theta_deficit_ratio;
      outline_x_scale = kEckert4X * (1.0 + cosine_theta);
      const double u = asin(cosine_theta);
      theta = kHalfPi - u;
      const double phi_deficit_ratio =
          fmin(fmax(eckert4_polar_deficit(u) / kEckert4P, 0.0), 1.0);
      phi_magnitude =
          kHalfPi -
          asin(sqrt(phi_deficit_ratio * (2.0 - phi_deficit_ratio)));

      // Re-solve after the public degree/radian round trip. At these
      // latitudes, rounding the returned degrees before a subsequent forward
      // operation is enough to move northing by micrometres. Reusing the
      // selected operation's bounded solver also preserves its exhausted-
      // Newton polar fallback for inverse outputs inside that discontinuity.
      if (phi_magnitude > 89.5 * kDegreesToRadians) {
        const double centre_degrees = phi_magnitude * kRadiansToDegrees;
        output_latitude_degrees = centre_degrees;
        const double public_phi = centre_degrees * kDegreesToRadians;
        bool fallback;
        if (!solve_eckert4_theta(public_phi, &theta, &fallback)) {
          return RowResult::kNumericalFailure;
        }
        phi_magnitude = public_phi;
        if (fallback) {
          sine_theta = 1.0;
          cosine_theta = 0.0;
        } else {
          sincos(theta, &sine_theta, &cosine_theta);
        }
      }
    } else {
      theta = asin(fmin(y_magnitude / kEckert4Y, 1.0));
      sincos(theta, &sine_theta, &cosine_theta);
      const double argument =
          (theta + sine_theta * cosine_theta + 2.0 * sine_theta) /
          kEckert4P;
      phi_magnitude = asin(fmin(fmax(argument, 0.0), 1.0));

      // The selected forward stops after its second Newton correction on one
      // side of the 88.239-degree correction-count transition. Its terminal
      // theta therefore retains the quadratic Newton error, while this
      // inverse recovers the mathematical root. Apply the midpoint of the
      // analytically bounded local Newton terminal error instead of replaying
      // the solver. The interval ends on the measured two-step side of the
      // three-step correction-count boundary. Preserve the input-derived
      // scale for strict outline classification before adjusting longitude.
      if (phi_magnitude >= kEckert4InverseCorrectionLower &&
          phi_magnitude <= kEckert4InverseCorrectionUpper) {
        outline_x_scale = kEckert4X * (1.0 + cosine_theta);
        const double centre_degrees = phi_magnitude * kRadiansToDegrees;
        output_latitude_degrees = centre_degrees;
        const double public_phi = centre_degrees * kDegreesToRadians;
        phi_magnitude = public_phi;
        cosine_theta = fma(-sine_theta,
                           kEckert4InverseTwoStepTerminalError,
                           cosine_theta);
      }
    }
    x_scale = kEckert4X * (1.0 + cosine_theta);
  } else if constexpr (Method == kCudaEckert6) {
    const double theta =
        y_magnitude == y_limit ? kHalfPi : y_magnitude / kEckert6Y;
    double sine_theta, cosine_theta;
    if (theta == kHalfPi) {
      sine_theta = 1.0;
      cosine_theta = 0.0;
    } else {
      sincos(theta, &sine_theta, &cosine_theta);
    }
    const double argument = (theta + sine_theta) / kEckert6P;
    phi_magnitude = asin(fmin(fmax(argument, 0.0), 1.0));
    x_scale = kEckert6X * (1.0 + cosine_theta);
  } else {
    if (!solve_natural_latitude(y_magnitude, &phi_magnitude)) {
      return RowResult::kNumericalFailure;
    }
    x_scale = natural_x_scale(phi_magnitude);
  }

  const double x_limit =
      kPi * (isfinite(outline_x_scale) ? outline_x_scale : x_scale);
  if constexpr (Method != kCudaMollweide) {
    if (!normalize_x_with_strict_outline(x, x_limit, p, &cx)) {
      return RowResult::kOutsideLimits;
    }
  } else if (x_scale != 0.0) {
    if (!normalize_x_with_strict_outline(x, x_limit, p, &cx)) {
      return RowResult::kOutsideLimits;
    }
  }

  double lam = x_scale == 0.0 ? 0.0 : cx / x_scale;
  lam = fmin(fmax(lam, -kPi), kPi);
  const double phi = copysign(phi_magnitude, cy);
  double lon;
  double lat;
  if constexpr (CanonicalGeographic) {
    lon = lam * kRadiansToDegrees;
    lat = isfinite(output_latitude_degrees)
              ? copysign(output_latitude_degrees, cy)
              : phi * kRadiansToDegrees;
  } else {
    lon = snap_geographic_boundary(represented_longitude(lam, p),
                                   p.forward_lon_min, p.forward_lon_max);
    lat = snap_geographic_boundary(phi * kRadiansToDegrees,
                                   p.forward_lat_min, p.forward_lat_max);
  }
  if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
  if constexpr (!CanonicalGeographic) {
    if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
  }
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

}  // namespace
