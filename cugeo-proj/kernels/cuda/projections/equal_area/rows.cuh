// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Equal-area forward and inverse row functions.
//
// The projection formulas are based on standard PROJ formulations.
// PROJ auth.cpp and projections/{aea,cea,laea}.cpp supply the selected
// operation's q ordering, authalic inverse, and polar-limit behavior.
// Modified for cugeo-proj's prepared parameters, strided buffers, validity,
// row-status, domain, in-place, checked-solver, and caller-stream contracts.
// Licensed under Apache-2.0 with PROJ's MIT terms; see
// THIRD_PARTY_NOTICES.md.
#pragma once

#include "authalic.cuh"
#include "parameters.cuh"

#include <cfloat>

namespace {

template <uint32_t Method, uint32_t Mode, bool HasGap = false,
          bool ExactCustomOblique = false>
__device__ __forceinline__ RowResult forward_row(
    double lon, double lat, const EqualAreaParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p)) return static_cast<RowResult>(
        cugeo_proj_geographic_bound_status(lon, lat));
  if constexpr (Method == kAlbersEqualArea && HasGap) {
    if (lon > p.p18 && lon < p.p19) {
      return static_cast<RowResult>(
          cugeo_proj_geographic_bound_status(lon, lat));
    }
  }

  const double lam = normalized_delta_longitude(lon, p.lam0);
  const double phi = lat * kDegreesToRadians;
  const double sine_phi = fabs(lat) == 90.0 ? copysign(1.0, lat) : sin(phi);
  double normalized_x;
  double normalized_y;

  if constexpr (Method == kAlbersEqualArea) {
    const double q = authalic_q(sine_phi, p.e, p.es);
    const double n = p.p14;
    const double C = p.p15;
    const double rho0 = p.p16;
    double radicand;
    if (!rounded_nonnegative(C - n * q, C, n * q, &radicand)) {
      return RowResult::kOutOfDomain;
    }
    const double rho = sqrt(radicand) / n;
    double sine_theta, cosine_theta;
    sincos(n * lam, &sine_theta, &cosine_theta);
    normalized_x = rho * sine_theta;
    normalized_y = fma(-rho, cosine_theta, rho0);
  } else if constexpr (Method == kCylindricalEqualArea) {
    const double q = authalic_q(sine_phi, p.e, p.es);
    const double k0 = p.p15;
    normalized_x = k0 * lam;
    normalized_y = 0.5 * q / k0;
  } else if constexpr (Mode == kLaeaNorthPole ||
                       Mode == kLaeaSouthPole) {
    const bool antipode =
        (Mode == kLaeaNorthPole && lat == -90.0) ||
        (Mode == kLaeaSouthPole && lat == 90.0);
    if (antipode) return RowResult::kOutOfDomain;
    const double qp = p.p16;
    const bool same_hemisphere =
        Mode == kLaeaNorthPole ? phi >= 0.0 : phi <= 0.0;
    // Direct qp-q loses enough absolute precision to exceed one micrometre in
    // projected radius out to roughly 0.27 degrees from either pole. Use the
    // conditioned pole-deficit identity through a conservative 0.5-degree
    // cap on the projection's own hemisphere.
    constexpr double kStablePolarCap = 0.5 * kDegreesToRadians;
    const double pole_distance = kHalfPi - fabs(phi);
    const bool stable_polar_cap =
        same_hemisphere && pole_distance <= kStablePolarCap;
    const double q = authalic_q(sine_phi, p.e, p.es);
    const double raw_radicand = stable_polar_cap
                                    ? authalic_pole_deficit_from_distance(
                                          pole_distance, p.e, p.es)
                                    : (Mode == kLaeaNorthPole ? qp - q : qp + q);
    if (raw_radicand == 0.0) {
      normalized_x = 0.0;
      normalized_y = 0.0;
    } else {
      // PROJ's laea returns the origin for a negative radicand.
      if (raw_radicand < 0.0) {
        return RowResult::kOutsideLimits;
      }
      const double rho = sqrt(raw_radicand);
      double sine_lam, cosine_lam;
      sincos(lam, &sine_lam, &cosine_lam);
      normalized_x = rho * sine_lam;
      normalized_y = Mode == kLaeaNorthPole ? -rho * cosine_lam
                                            : rho * cosine_lam;
    }
  } else {
    const double qp = p.p16;
    double sin_beta;
    double cos_beta;
    const double pole_gap_degrees = 90.0 - fabs(lat);
    constexpr double kStableAuthalicPolarCapDegrees = 0.1;
    if (pole_gap_degrees <= kStableAuthalicPolarCapDegrees) {
      double normalized_deficit;
      if constexpr (ExactCustomOblique) {
        normalized_deficit = wgs84_authalic_pole_deficit(
            pole_gap_degrees * kDegreesToRadians);
      } else {
        normalized_deficit =
            fmin(2.0,
                 fmax(0.0,
                      authalic_pole_deficit_from_distance(
                          pole_gap_degrees * kDegreesToRadians, p.e, p.es) /
                          qp));
      }
      sin_beta = copysign(1.0 - normalized_deficit, phi);
      cos_beta =
          sqrt(normalized_deficit * (2.0 - normalized_deficit));
    } else {
      if constexpr (ExactCustomOblique) {
        sin_beta = wgs84_authalic_sine(sine_phi);
      } else {
        const double q = authalic_q(sine_phi, p.e, p.es);
        sin_beta = fmin(1.0, fmax(-1.0, q / qp));
      }
      cos_beta = sqrt(fmax(
          0.0, __dadd_rn(1.0, -__dmul_rn(sin_beta, sin_beta))));
    }
    const double checked_sin_beta = sin_beta;
    const bool antipode = within_ulps(phi, -p.p19, 4.0) &&
                          within_ulps(fabs(lam), kPi, 4.0);
    if (antipode) return RowResult::kOutOfDomain;

    double sine_lam, cosine_lam;
    sincos(lam, &sine_lam, &cosine_lam);
    double vector_x_azimuth = cos_beta * sine_lam;
    double north_numerator =
        p.p18 * checked_sin_beta - p.p17 * cos_beta * cosine_lam;
    double denominator = __dadd_rn(
        __dadd_rn(1.0, __dmul_rn(p.p17, checked_sin_beta)),
        __dmul_rn(__dmul_rn(p.p18, cos_beta), cosine_lam));

    // Close to the antipode, replace cancellation-prone dot products with
    // half-angle/vector-sum identities. Ordinary points retain the shorter
    // native path and bit-level agreement with the selected PROJ formula.
    constexpr double kStableAntipodeDenominator = 2.0e-3;
    bool exact_custom_antipode = false;
    if (denominator <= kStableAntipodeDenominator) {
      exact_custom_antipode = ExactCustomOblique;
      double beta = asin(sin_beta);
      double beta0 = p.p20;
      double mu = kPi - fabs(lam);
      double lambda_sign = lam;
      double exact_sine_beta_delta = 0.0;
      double exact_cosine_beta_delta = 0.0;
      double exact_sine_half_beta_delta = 0.0;
      double exact_cosine_half_beta_delta = 0.0;
      if (exact_custom_antipode) {
        // Work in small offsets from the exact antipode. Forming phi, beta,
        // and lambda as full angles loses source-coordinate bits which the
        // LAEA scale amplifies near its strict outline.
        const double latitude_delta_degrees = lat + 35.0;
        double latitude_delta = latitude_delta_degrees * kDegreesToRadians;
        latitude_delta +=
            fma(latitude_delta_degrees, kDegreesToRadians, -latitude_delta) +
            latitude_delta_degrees * kExactDegreesToRadiansLow;
        const double sine_half_latitude_delta = sin(0.5 * latitude_delta);
        const double sine_delta =
            2.0 * cos(-kCustomObliqueLaeaPhi0 + 0.5 * latitude_delta) *
            sine_half_latitude_delta;
        const double reference_sine = -0x1.25abcf87c4978p-1;
        const double latitude_sine = reference_sine + sine_delta;
        const double reference_denominator =
            1.0 - p.es * reference_sine * reference_sine;
        const double latitude_denominator =
            1.0 - p.es * latitude_sine * latitude_sine;
        const double cross_denominator =
            1.0 - p.es * latitude_sine * reference_sine;
        const double rational_difference =
            sine_delta * (1.0 + p.es * latitude_sine * reference_sine) /
            (latitude_denominator * reference_denominator);
        const double atanh_difference =
            laea_small_atanh(p.e * sine_delta / cross_denominator) / p.e;
        const double q_difference =
            (1.0 - p.es) * (rational_difference + atanh_difference);
        double sine_beta_difference = q_difference / kExactWgs84Qp;
        sine_beta_difference +=
            (fma(-sine_beta_difference, kExactWgs84Qp, q_difference) -
             sine_beta_difference * kExactWgs84QpLow) /
            kExactWgs84Qp;

        double beta_delta =
            sine_beta_difference / kExactCustomObliqueLaeaCosBeta0;
#pragma unroll
        for (int iteration = 0; iteration < 3; ++iteration) {
          double sine_beta_delta;
          double cosine_beta_delta;
          double one_minus_cosine_beta_delta;
          laea_small_angle_components(
              beta_delta, &sine_beta_delta, &cosine_beta_delta,
              &one_minus_cosine_beta_delta);
          const double residual =
              fma(kExactCustomObliqueLaeaSinBeta0,
                  one_minus_cosine_beta_delta,
                  kExactCustomObliqueLaeaCosBeta0 * sine_beta_delta) -
              sine_beta_difference;
          const double derivative =
              kExactCustomObliqueLaeaSinBeta0 * sine_beta_delta +
              kExactCustomObliqueLaeaCosBeta0 * cosine_beta_delta;
          beta_delta -= residual / derivative;
        }
        beta = -kExactCustomObliqueLaeaBeta0 + beta_delta;
        beta0 = kExactCustomObliqueLaeaBeta0;

        const double longitude_delta_degrees = fabs(lon + 170.0);
        mu = longitude_delta_degrees * kDegreesToRadians;
        mu +=
            fma(longitude_delta_degrees, kDegreesToRadians, -mu) +
            longitude_delta_degrees * kExactDegreesToRadiansLow;
        lambda_sign = lon < -170.0 ? 1.0 : -1.0;

        double one_minus_cosine_beta_delta;
        laea_small_angle_components(
            beta_delta, &exact_sine_beta_delta, &exact_cosine_beta_delta,
            &one_minus_cosine_beta_delta);
        double one_minus_cosine_half_beta_delta;
        laea_small_angle_components(
            0.5 * beta_delta, &exact_sine_half_beta_delta,
            &exact_cosine_half_beta_delta,
            &one_minus_cosine_half_beta_delta);
        sin_beta =
            fma(kExactCustomObliqueLaeaCosBeta0, exact_sine_beta_delta,
                -kExactCustomObliqueLaeaSinBeta0 * exact_cosine_beta_delta);
        cos_beta =
            fma(kExactCustomObliqueLaeaSinBeta0, exact_sine_beta_delta,
                kExactCustomObliqueLaeaCosBeta0 * exact_cosine_beta_delta);
      }
      double sine_mu;
      double sine_half_mu;
      if (exact_custom_antipode) {
        double cosine_half_mu;
        double one_minus_cosine_half_mu;
        laea_small_angle_components(0.5 * mu, &sine_half_mu,
                                    &cosine_half_mu,
                                    &one_minus_cosine_half_mu);
        sine_mu = 2.0 * sine_half_mu * cosine_half_mu;
      } else {
        sine_mu = sin(mu);
        sine_half_mu = sin(0.5 * mu);
      }
      const double sum_half = 0.5 * (beta + beta0);
      const double difference_half = 0.5 * (beta0 - beta);
      const double sine_sum_half =
          exact_custom_antipode ? exact_sine_half_beta_delta : sin(sum_half);
      const double sine_difference_half =
          exact_custom_antipode
              ? fma(kExactCustomObliqueLaeaSinBeta0,
                    exact_cosine_half_beta_delta,
                    -kExactCustomObliqueLaeaCosBeta0 *
                        exact_sine_half_beta_delta)
              : sin(difference_half);
      const double cosine_difference_half =
          exact_custom_antipode
              ? fma(kExactCustomObliqueLaeaCosBeta0,
                    exact_cosine_half_beta_delta,
                    kExactCustomObliqueLaeaSinBeta0 *
                        exact_sine_half_beta_delta)
              : cos(difference_half);
      const double vector_x_center =
          -2.0 * sine_sum_half * sine_difference_half +
          2.0 * cos_beta * sine_half_mu * sine_half_mu;
      vector_x_azimuth = copysign(cos_beta * sine_mu, lambda_sign);
      const double vector_z =
          2.0 * sine_sum_half * cosine_difference_half;
      if (exact_custom_antipode) {
        const double x_square = vector_x_center * vector_x_center;
        const double azimuth_square = vector_x_azimuth * vector_x_azimuth;
        const double z_square = vector_z * vector_z;
        const double first_sum = x_square + azimuth_square;
        const double sum = first_sum + z_square;
        const double first_partial = first_sum - x_square;
        const double sum_partial = sum - first_sum;
        const double sum_error =
            (x_square - (first_sum - first_partial)) +
            (azimuth_square - first_partial) +
            (first_sum - (sum - sum_partial)) + (z_square - sum_partial) +
            fma(vector_x_center, vector_x_center, -x_square) +
            fma(vector_x_azimuth, vector_x_azimuth, -azimuth_square) +
            fma(vector_z, vector_z, -z_square);
        denominator = 0.5 * (sum + sum_error);
      } else {
        denominator =
            0.5 * (vector_x_center * vector_x_center +
                   vector_x_azimuth * vector_x_azimuth + vector_z * vector_z);
      }
      north_numerator =
          (exact_custom_antipode ? exact_sine_beta_delta
                                 : sin(beta + beta0)) -
          2.0 * (exact_custom_antipode
                     ? kExactCustomObliqueLaeaSinBeta0
                     : p.p17) *
              cos_beta * sine_half_mu * sine_half_mu;
    }

    if (denominator == 0.0) return RowResult::kOutOfDomain;
    if (!isfinite(denominator) || denominator < 0.0) {
      return RowResult::kNumericalFailure;
    }

    const double root_scale = sqrt(2.0 / denominator);
    if (exact_custom_antipode) {
      const double scale = kCustomObliqueLaeaRq * root_scale;
      const double scale_low =
          fma(kCustomObliqueLaeaRq, root_scale, -scale) +
          kCustomObliqueLaeaRqLow * root_scale;
      const double x_scale = scale * kCustomObliqueLaeaD;
      const double x_scale_low =
          fma(scale, kCustomObliqueLaeaD, -x_scale) +
          scale_low * kCustomObliqueLaeaD +
          scale * kCustomObliqueLaeaDLow;
      normalized_x = fma(x_scale, vector_x_azimuth,
                         x_scale_low * vector_x_azimuth);
      const double y_scale = scale / kCustomObliqueLaeaD;
      const double y_scale_low =
          (fma(-y_scale, kCustomObliqueLaeaD, scale) + scale_low -
           y_scale * kCustomObliqueLaeaDLow) /
          kCustomObliqueLaeaD;
      normalized_y =
          fma(y_scale, north_numerator, y_scale_low * north_numerator);
    } else {
      const double scale = p.p14 * root_scale;
      normalized_x = scale * p.p15 * vector_x_azimuth;
      normalized_y = (scale / p.p15) * north_numerator;
    }
  }

  const double x = fma(p.a, normalized_x, p.x0);
  const double y = fma(p.a, normalized_y, p.y0);
  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

__device__ __forceinline__ RowResult finish_inverse(
    double lam, double phi, const EqualAreaParameters& p, double* out_lon,
    double* out_lat) {
  double lon = represented_longitude(lam, p);
  double lat = phi * kRadiansToDegrees;
  if (p.forward_lon_min == -180.0 && p.forward_lon_max == 180.0 &&
      p.forward_lat_min == -90.0 && p.forward_lat_max == 90.0) {
    constexpr double kLatitudeRoundoff =
        16.0 * DBL_EPSILON * 90.0;
    if (lat < -90.0 && -90.0 - lat <= kLatitudeRoundoff) lat = -90.0;
    if (lat > 90.0 && lat - 90.0 <= kLatitudeRoundoff) lat = 90.0;
    if (!isfinite(lon) || !isfinite(lat)) {
      return RowResult::kNumericalFailure;
    }
    if (lat < -90.0 || lat > 90.0) return RowResult::kOutsideLimits;
    *out_lon = lon;
    *out_lat = lat;
    return RowResult::kOk;
  }
  lon = snap_geographic_boundary(lon, p.forward_lon_min, p.forward_lon_max);
  lat = snap_geographic_boundary(lat, p.forward_lat_min, p.forward_lat_max);
  if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
  if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

template <uint32_t Method, uint32_t Mode, bool ExactCustomOblique = false>
__device__ __forceinline__ RowResult inverse_row(
    double x, double y, const EqualAreaParameters& p, double* out_lon,
    double* out_lat) {
  if (!projected_domain(x, y, p)) return RowResult::kOutsideLimits;
  const double normalized_x = Method == kLambertAzimuthalEqualArea
                                  ? (x - p.x0) / p.a
                                  : (x - p.x0) * p.inverse_a;
  const double normalized_y = Method == kLambertAzimuthalEqualArea
                                  ? (y - p.y0) / p.a
                                  : (y - p.y0) * p.inverse_a;
  if (!isfinite(normalized_x) || !isfinite(normalized_y)) {
    return RowResult::kNumericalFailure;
  }

  double lam;
  double phi;
  if constexpr (Method == kAlbersEqualArea) {
    const double n = p.p14;
    double dy = p.p16 - normalized_y;
    double adjusted_x = normalized_x;
    double rho = hypot(adjusted_x, dy);
    if (n < 0.0) {
      rho = -rho;
      adjusted_x = -adjusted_x;
      dy = -dy;
    }
    if (rho == 0.0) {
      lam = 0.0;
      phi = copysign(kHalfPi, n);
    } else {
      lam = atan2(adjusted_x, dy) * p.inverse_p14;
      double q = (p.p15 - (rho * n) * (rho * n)) * p.inverse_p14;
      snap_authalic_pole(&q, p.p17);
      if (fabs(q) > p.p17) return RowResult::kOutsideLimits;
      if (!inverse_authalic_q(q, p.p17, p.e, p.es, p.inverse_e,
                              p.inverse_two_one_minus_es, -1.0, &phi)) {
        return RowResult::kNumericalFailure;
      }
    }
  } else if constexpr (Method == kCylindricalEqualArea) {
    lam = normalized_x * p.inverse_p15;
    const double pole_y = p.a * (0.5 * p.p14 / p.p15);
    const double relative_y = y - p.y0;
    double q = 2.0 * normalized_y * p.p15;
    double pole_distance_hint = -1.0;
    const double absolute_y = fabs(relative_y);
    if (absolute_y >= pole_y) {
      if (absolute_y == pole_y &&
          ((relative_y > 0.0 && p.forward_lat_max == 90.0) ||
           (relative_y < 0.0 && p.forward_lat_min == -90.0))) {
        q = copysign(p.p14, relative_y);
      } else if (absolute_y > pole_y &&
                 absolute_y - pole_y <= 8.0 * ulp_size(pole_y)) {
        q = copysign(p.p14, relative_y);
      }
    } else {
      // Preserve the public coordinate's pole distance before reconstructing
      // q. Near a pole, q itself has too little absolute precision to retain
      // every distinct projected fp64 input.
      const double projected_gap = pole_y - absolute_y;
      if (projected_gap <= 0.5e-6 * p.a / p.p15) {
        const double twice_k0 = 2.0 * p.p15;
        const double numerator = absolute_y * twice_k0;
        const double numerator_error =
            fma(absolute_y, twice_k0, -numerator);
        const double quotient = numerator / p.a;
        const double quotient_error =
            (fma(-quotient, p.a, numerator) + numerator_error) / p.a;
        const double difference = p.p14 - quotient;
        const double recovered_quotient = difference - p.p14;
        const double difference_error =
            (p.p14 - (difference - recovered_quotient)) +
            (-quotient - recovered_quotient);
        pole_distance_hint =
            difference + (difference_error - quotient_error);
      }
      if (fabs(q) >= p.p14) q = copysign(p.p14, relative_y);
    }
    if (fabs(q) > p.p14) return RowResult::kOutsideLimits;
    if (!inverse_authalic_q(q, p.p14, p.e, p.es, p.inverse_e,
                            p.inverse_two_one_minus_es, pole_distance_hint,
                            &phi)) {
      return RowResult::kNumericalFailure;
    }
  } else if constexpr (Mode == kLaeaNorthPole ||
                       Mode == kLaeaSouthPole) {
    double radius = hypot(normalized_x, normalized_y);
    const double limit = sqrt(2.0 * p.p16);
    if (radius > limit && radius - limit <= 8.0 * ulp_size(limit)) {
      radius = limit;
    }
    if (radius > limit) return RowResult::kOutsideLimits;
    if (radius == 0.0) return finish_inverse(0.0, p.p19, p, out_lon, out_lat);
    if (radius == limit) {
      // The opposite pole has no unique longitude; use the central meridian.
      return finish_inverse(0.0, -p.p19, p, out_lon, out_lat);
    }
    const double radius_squared = radius * radius;
    const double sin_beta = Mode == kLaeaNorthPole
                                ? 1.0 - radius_squared / p.p16
                                : radius_squared / p.p16 - 1.0;
    lam = Mode == kLaeaNorthPole ? atan2(normalized_x, -normalized_y)
                                 : atan2(normalized_x, normalized_y);
    const double bounded_sin_beta = fmin(1.0, fmax(-1.0, sin_beta));
    double q = p.p16 * bounded_sin_beta;
    double pole_distance_hint = -1.0;
    if (fabs(bounded_sin_beta) > 0.999998) {
      const bool selected_pole = Mode == kLaeaNorthPole
                                     ? bounded_sin_beta >= 0.0
                                     : bounded_sin_beta <= 0.0;
      pole_distance_hint = selected_pole
                               ? radius_squared
                               : fma(-radius, radius, 2.0 * p.p16);
      if (!(pole_distance_hint >= 0.0) || !isfinite(pole_distance_hint)) {
        return RowResult::kNumericalFailure;
      }
      q = copysign(p.p16 - pole_distance_hint, bounded_sin_beta);
    }
    if (!inverse_authalic_q(q, p.p16, p.e, p.es, p.inverse_e,
                            p.inverse_two_one_minus_es, pole_distance_hint,
                            &phi)) {
      return RowResult::kNumericalFailure;
    }
  } else {
    double adjusted_x = normalized_x * p.inverse_p15;
    double adjusted_y = normalized_y * p.p15;
    if (adjusted_x == 0.0 && adjusted_y == 0.0) {
      return finish_inverse(0.0, p.p19, p, out_lon, out_lat);
    }

    double cosine_ce;
    double sine_ce_over_radius;
    bool stable_outline = false;
    const double inverse_twice_rq = 0.5 / p.p14;
    const double unit_x = adjusted_x * inverse_twice_rq;
    const double unit_y = adjusted_y * inverse_twice_rq;
    double unit_radius_square = fma(unit_x, unit_x, unit_y * unit_y);
    double one_minus_unit_radius_square = 1.0 - unit_radius_square;
    double adjusted_x_low = 0.0;
    double adjusted_y_low = 0.0;
    double rq_low = 0.0;
    double rq_high = p.p14;
    if (one_minus_unit_radius_square <= 1.0e-3) {
      stable_outline = true;
      const double unit_x_square = unit_x * unit_x;
      const double unit_y_square = unit_y * unit_y;
      unit_radius_square = unit_x_square + unit_y_square;
      const double partial = unit_radius_square - unit_x_square;
      const double unit_radius_square_error =
          (unit_x_square - (unit_radius_square - partial)) +
          (unit_y_square - partial) +
          fma(unit_x, unit_x, -unit_x_square) +
          fma(unit_y, unit_y, -unit_y_square);
      one_minus_unit_radius_square =
          (1.0 - unit_radius_square) - unit_radius_square_error;
      if constexpr (ExactCustomOblique) {
        const double raw_x = x - p.x0;
        const double raw_y = y - p.y0;
        const double x_virtual = x - raw_x;
        const double y_virtual = y - raw_y;
        const double raw_x_low =
            (x - (raw_x + x_virtual)) + (x_virtual - p.x0);
        const double raw_y_low =
            (y - (raw_y + y_virtual)) + (y_virtual - p.y0);
        const double normalized_x_low =
            (fma(-normalized_x, p.a, raw_x) + raw_x_low) / p.a;
        const double normalized_y_low =
            (fma(-normalized_y, p.a, raw_y) + raw_y_low) / p.a;
        adjusted_x = normalized_x / p.p15;
        adjusted_x_low =
            (fma(-adjusted_x, p.p15, normalized_x) + normalized_x_low -
             adjusted_x * kCustomObliqueLaeaDLow) /
            p.p15;
        adjusted_y = normalized_y * p.p15;
        adjusted_y_low =
            fma(normalized_y, p.p15, -adjusted_y) +
            normalized_y_low * p.p15 +
            normalized_y * kCustomObliqueLaeaDLow;
        const double twice_rq = 2.0 * kCustomObliqueLaeaRq;
        const double precise_unit_x = adjusted_x / twice_rq;
        const double precise_unit_y = adjusted_y / twice_rq;
        const double precise_unit_x_low =
            (fma(-precise_unit_x, twice_rq, adjusted_x) + adjusted_x_low -
             precise_unit_x * (2.0 * kCustomObliqueLaeaRqLow)) /
            twice_rq;
        const double precise_unit_y_low =
            (fma(-precise_unit_y, twice_rq, adjusted_y) + adjusted_y_low -
             precise_unit_y * (2.0 * kCustomObliqueLaeaRqLow)) /
            twice_rq;
        const double precise_x_square = precise_unit_x * precise_unit_x;
        const double precise_y_square = precise_unit_y * precise_unit_y;
        const double precise_sum = precise_x_square + precise_y_square;
        const double precise_partial = precise_sum - precise_x_square;
        double precise_sum_error =
            (precise_x_square - (precise_sum - precise_partial)) +
            (precise_y_square - precise_partial) +
            fma(precise_unit_x, precise_unit_x, -precise_x_square) +
            fma(precise_unit_y, precise_unit_y, -precise_y_square);
        precise_sum_error =
            fma(2.0 * precise_unit_x, precise_unit_x_low, precise_sum_error);
        precise_sum_error =
            fma(2.0 * precise_unit_y, precise_unit_y_low, precise_sum_error);
        one_minus_unit_radius_square =
            (1.0 - precise_sum) - precise_sum_error;
        rq_low = kCustomObliqueLaeaRqLow;
        rq_high = kCustomObliqueLaeaRq;
      }
    }
    // The compensated squared half-angle is positive exactly inside the
    // outline. This avoids a square root and a corrected hypot on every row
    // while preserving the strict rejection of the non-unique antipode.
    if (!(one_minus_unit_radius_square > 0.0)) {
      return RowResult::kOutsideLimits;
    }
    // With t=r/(2Rq), cos(c)=1-2t^2 and sin(c)/r=sqrt(1-t^2)/Rq.
    // These identities avoid an asin+sincos pair for every ordinary row.  The
    // compensated deficit and low parts above retain the strict outline path.
    const double half_angle_cosine =
        sqrt(fmax(0.0, one_minus_unit_radius_square));
    cosine_ce = fma(2.0, one_minus_unit_radius_square, -1.0);
    sine_ce_over_radius = half_angle_cosine / rq_high;
    if (rq_low != 0.0) {
      sine_ce_over_radius +=
          (fma(-sine_ce_over_radius, rq_high, half_angle_cosine) -
           sine_ce_over_radius * rq_low) /
          rq_high;
    }
    double sin_beta;
    double longitude_numerator;
    double longitude_denominator;
    if (stable_outline && Mode == kLaeaOblique) {
      const double y_sine =
          fma(adjusted_y, sine_ce_over_radius,
              adjusted_y_low * sine_ce_over_radius);
      sin_beta = fma(y_sine, p.p18, cosine_ce * p.p17);
      longitude_numerator =
          fma(adjusted_x, sine_ce_over_radius,
              adjusted_x_low * sine_ce_over_radius);
      longitude_denominator =
          fma(-y_sine, p.p17, p.p18 * cosine_ce);
    } else if (stable_outline) {
      sin_beta = adjusted_y * sine_ce_over_radius;
      longitude_numerator = adjusted_x * sine_ce_over_radius;
      longitude_denominator = cosine_ce;
    } else if constexpr (Mode == kLaeaOblique) {
      const double y_sine = adjusted_y * sine_ce_over_radius;
      sin_beta = fma(y_sine, p.p18, cosine_ce * p.p17);
      longitude_numerator = adjusted_x * sine_ce_over_radius;
      longitude_denominator =
          fma(-y_sine, p.p17, p.p18 * cosine_ce);
    } else {
      sin_beta = adjusted_y * sine_ce_over_radius;
      longitude_numerator = adjusted_x * sine_ce_over_radius;
      longitude_denominator = cosine_ce;
    }
    lam = atan2(longitude_numerator, longitude_denominator);
    if (!isfinite(sin_beta) ||
        (fabs(sin_beta) > 1.0 && fabs(sin_beta) - 1.0 > 8.0 * DBL_EPSILON)) {
      return RowResult::kNumericalFailure;
    }
    sin_beta = fmin(1.0, fmax(-1.0, sin_beta));
    if constexpr (Mode == kLaeaOblique || Mode == kLaeaEquatorial) {
      double q = p.p16 * sin_beta;
      double pole_distance_hint = -1.0;
      if (fabs(sin_beta) > 0.999998) {
        if constexpr (Mode == kLaeaOblique) {
          const double y_sine = adjusted_y * sine_ce_over_radius;
          longitude_denominator =
              fma(-y_sine, p.p17, p.p18 * cosine_ce);
          lam = atan2(longitude_numerator, longitude_denominator);
        }
        // The two longitude terms form cos(beta). Near an authalic pole this
        // retains the small complement that sin(beta) rounds away. Recover
        // qp-|q| as qp*cos(beta)^2/(1+|sin(beta)|), then let the common exact
        // authalic inverse use its conditioned polar path.
        const double cosine_square =
            fma(longitude_numerator, longitude_numerator,
                longitude_denominator * longitude_denominator);
        if (!isfinite(cosine_square) || cosine_square < 0.0 ||
            cosine_square > 1.0 + 16.0 * DBL_EPSILON) {
          return RowResult::kNumericalFailure;
        }
        const double bounded_cosine_square =
            fmin(1.0, fmax(0.0, cosine_square));
        const double sine_magnitude =
            sqrt(fmax(0.0, 1.0 - bounded_cosine_square));
        pole_distance_hint =
            p.p16 * bounded_cosine_square / (1.0 + sine_magnitude);
        q = copysign(p.p16 - pole_distance_hint, sin_beta);
      }
      if (!inverse_authalic_q(q, p.p16, p.e, p.es, p.inverse_e,
                              p.inverse_two_one_minus_es, pole_distance_hint,
                              &phi)) {
        return RowResult::kNumericalFailure;
      }
    } else if (!inverse_authalic_q(p.p16 * sin_beta, p.p16, p.e, p.es,
                                   p.inverse_e,
                                   p.inverse_two_one_minus_es, -1.0, &phi)) {
      return RowResult::kNumericalFailure;
    }
  }

  return finish_inverse(lam, phi, p, out_lon, out_lat);
}

}  // namespace
