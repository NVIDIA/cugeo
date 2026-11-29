// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Equal-area authalic latitude series, inverse solvers, and polar snapping.
//
// The projection formulas are based on standard PROJ formulations.
// PROJ auth.cpp and projections/{aea,cea,laea}.cpp supply the selected
// operation's q ordering, authalic inverse, and polar-limit behavior.
// Modified for cugeo-proj's prepared parameters, strided buffers, validity,
// row-status, domain, in-place, checked-solver, and caller-stream contracts.
// Licensed under Apache-2.0 with PROJ's MIT terms; see
// THIRD_PARTY_NOTICES.md.
#pragma once

#include "parameters.cuh"

#include <cfloat>

namespace {

__device__ __forceinline__ double authalic_q(double sine, double e,
                                              double es) {
  if (e == 0.0) return 2.0 * sine;
  // PROJ's selected operation evaluates this scalar expression without FMA
  // contraction.  A two-ULP change in q is amplified by the polar square
  // root, so make each IEEE-754 operation explicit instead of relying on the
  // compiler's contraction choice.
  const double e_sine = __dmul_rn(e, sine);
  const double denominator =
      __dadd_rn(1.0, -__dmul_rn(e_sine, e_sine));
  const double ratio = __ddiv_rn(__dadd_rn(1.0, -e_sine),
                                 __dadd_rn(1.0, e_sine));
  // Keep PROJ's divide-then-multiply evaluation order.
  const double log_term =
      __dmul_rn(__ddiv_rn(0.5, e), log(ratio));
  return __dmul_rn(__dadd_rn(1.0, -es),
                   __dadd_rn(__ddiv_rn(sine, denominator), -log_term));
}

// For the exact registered WGS 84 profile, evaluate q/qp directly from its
// uniformly convergent even-power series. The final coefficient makes the
// Horner polynomial round to one at |sine|=1; the stable polar-cap branch
// below retains its cancellation-free deficit evaluation.
__device__ __forceinline__ double wgs84_authalic_sine(double sine) {
  const double argument = sine * sine;
  const double polynomial =
      fma(argument,
          fma(argument,
              fma(argument,
                  fma(argument,
                      fma(argument,
                          fma(argument,
                              fma(argument, 0x1.70d44b25aa586p-52,
                                  0x1.b2923eb7405a3p-45),
                              0x1.00dee5ef7f0d8p-37),
                          0x1.315357e48c828p-30),
                      0x1.6e80b709bc336p-23),
                  0x1.c11a72a2a4478p-16),
              0x1.232cafb99f3a7p-8),
          0x1.fdb61ea809dc1p-1);
  return sine * polynomial;
}

__device__ __forceinline__ double wgs84_authalic_pole_deficit(
    double pole_distance) {
  const double sine_half_distance = sin(0.5 * pole_distance);
  const double d = 2.0 * sine_half_distance * sine_half_distance;
  return d *
         fma(d, fma(d, 0x1.351d855f3beffp-8, -0x1.bda6f320e67bep-7),
             0x1.024d6f1dc1b26p+0);
}

__device__ __forceinline__ double authalic_pole_deficit_from_distance(
    double pole_distance, double e, double es) {
  // Form qp-q(|sin(phi)|) directly. Subtracting two near-equal authalic q
  // values loses the bits that control polar LAEA radius. The rational
  // difference and atanh subtraction identity below remain conditioned at the
  // pole. Form d=1-s from the half-angle so sub-degree polar gaps survive even
  // when sin(phi) rounds to one.
  const double sine_half_distance = sin(0.5 * pole_distance);
  const double d = 2.0 * sine_half_distance * sine_half_distance;
  if (e == 0.0) return 2.0 * d;
  const double sine = 1.0 - d;
  const double one_minus_es_sine = 1.0 - es * sine;
  const double rational =
      d * (1.0 + es * sine) / (1.0 - es * sine * sine);
  const double atanh_argument = e * d / one_minus_es_sine;
  return rational + (1.0 - es) * atanh(atanh_argument) / e;
}

__device__ __forceinline__ double inverse_path_authalic_q(
    double sine, double e, double es, double inverse_e) {
  if (e == 0.0) return 2.0 * sine;
  const double e_sine = e * sine;
  return (1.0 - es) *
         (sine / (1.0 - e_sine * e_sine) -
          0.5 * log((1.0 - e_sine) / (1.0 + e_sine)) * inverse_e);
}

__device__ __forceinline__ double ulp_size(double value) {
  const double magnitude = fabs(value);
  const unsigned long long bits =
      static_cast<unsigned long long>(__double_as_longlong(magnitude));
  return __longlong_as_double(static_cast<long long>(bits + 1ULL)) - magnitude;
}

__device__ __forceinline__ bool snap_authalic_pole(double* q, double qp) {
  if (!isfinite(*q)) return false;
  if (fabs(*q) < qp) return false;
  const double distance = fabs(fabs(*q) - qp);
  // Eight representable q values cover arithmetic reconstruction at an exact
  // projected pole. The ULP-based bound does not absorb a physically meaningful
  // near-pole interval.
  if (distance <= 8.0 * ulp_size(qp)) {
    *q = copysign(qp, *q);
    return true;
  }
  return false;
}

__device__ __forceinline__ bool rounded_nonnegative(double value,
                                                     double first_term,
                                                     double second_term,
                                                     double* bounded) {
  if (value >= 0.0) {
    *bounded = value;
    return true;
  }
  const double scale =
      fmax(1.0, fmax(fabs(first_term), fabs(second_term)));
  if (-value <= 16.0 * DBL_EPSILON * scale) {
    *bounded = 0.0;
    return true;
  }
  return false;
}

__device__ __forceinline__ void laea_small_angle_components(
    double angle, double* sine, double* cosine,
    double* one_minus_cosine) {
  if (fabs(angle) > 0.125) {
    sincos(angle, sine, cosine);
    const double sine_half = sin(0.5 * angle);
    *one_minus_cosine = 2.0 * sine_half * sine_half;
    return;
  }
  const double square = angle * angle;
  const double sine_polynomial =
      fma(square,
          fma(square,
              fma(square,
                  fma(square,
                      fma(square, fma(square, 1.0 / 6227020800.0,
                                      -1.0 / 39916800.0),
                          1.0 / 362880.0),
                      -1.0 / 5040.0),
                  1.0 / 120.0),
              -1.0 / 6.0),
          1.0);
  const double cosine_deficit_polynomial =
      fma(square,
          fma(square,
              fma(square,
                  fma(square,
                      fma(square, -1.0 / 479001600.0,
                          1.0 / 3628800.0),
                      -1.0 / 40320.0),
                  1.0 / 720.0),
              -1.0 / 24.0),
          0.5);
  *sine = angle * sine_polynomial;
  *one_minus_cosine = square * cosine_deficit_polynomial;
  *cosine = 1.0 - *one_minus_cosine;
}

__device__ __forceinline__ double laea_small_atanh(double value) {
  if (fabs(value) > 0.01) return atanh(value);
  const double square = value * value;
  return value *
         fma(square,
             fma(square,
                 fma(square,
                     fma(square, fma(square, 1.0 / 11.0, 1.0 / 9.0),
                         1.0 / 7.0),
                     1.0 / 5.0),
                 1.0 / 3.0),
             1.0);
}

__device__ __forceinline__ bool inverse_authalic_q(double q, double qp,
                                                    double e, double es,
                                                    double inverse_e,
                                                    double inverse_two_one_minus_es,
                                                    double pole_distance_hint,
                                                    double* phi_out) {
  if (!isfinite(q) || fabs(q) > qp) return false;
  if ((q == qp || q == -qp) && pole_distance_hint < 0.0) {
    *phi_out = copysign(kHalfPi, q);
    return true;
  }
  const double pole_distance = pole_distance_hint >= 0.0
                                   ? pole_distance_hint
                                   : qp - fabs(q);
  if (pole_distance == 0.0) {
    *phi_out = copysign(kHalfPi, q);
    return true;
  }
  if (pole_distance_hint >= 0.0 && es <= 0.02 &&
      pole_distance <= 16384.0 * ulp_size(qp)) {
    // Near a pole, form u=pi/2-|phi| from the well-conditioned q deficit.
    // With z=(qp-|q|)(1-es), series reversion gives
    // u^2=z-b*z^2+O(z^3), b=-(1+11es)/(12(1-es)). For terrestrial
    // eccentricities and this bound, the omitted term is below 10 nm on a
    // 6400 km semi-major axis. This path is confined to the representational
    // pole band where reconstructing q itself cannot retain every projected
    // fp64 input.
    const double z = pole_distance * (1.0 - es);
    const double b = -(1.0 + 11.0 * es) / (12.0 * (1.0 - es));
    const double complement_squared = z * (1.0 - b * z);
    if (!(complement_squared > 0.0) || !isfinite(complement_squared)) {
      return false;
    }
    *phi_out = copysign(kHalfPi - sqrt(complement_squared), q);
    return isfinite(*phi_out);
  }
  if (pole_distance_hint >= 0.0 && es <= 0.02) {
    // The reconstructed q value has only absolute fp64 precision. That is not
    // enough near a pole because the inverse square root amplifies one q ULP
    // beyond the one-micrometre contract. Solve the conditioned pole deficit
    // directly while the projected coordinate still supplies its low bits.
    CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
    double complement = sqrt(pole_distance * (1.0 - es));
    for (int iteration = 0; iteration < 8; ++iteration) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
          kTelemetryEqualAreaAuthalicInverse, iteration);
      double sine_complement;
      double cosine_complement;
      sincos(complement, &sine_complement, &cosine_complement);
      const double denominator = 1.0 - es * cosine_complement * cosine_complement;
      const double derivative =
          2.0 * (1.0 - es) * sine_complement /
          (denominator * denominator);
      const double residual =
          authalic_pole_deficit_from_distance(complement, e, es) -
          pole_distance;
      if (!isfinite(derivative) || !(derivative > 0.0) ||
          !isfinite(residual)) {
        CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
            kTelemetryEqualAreaAuthalicInverse, false, false);
      }
      const double step = residual / derivative;
      complement -= step;
      if (!isfinite(complement) || !(complement > 0.0) ||
          complement >= kHalfPi) {
        CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
            kTelemetryEqualAreaAuthalicInverse, false, false);
      }
      if (fabs(step) <= 2.0 * DBL_EPSILON) break;
    }
    *phi_out = copysign(kHalfPi - complement, q);
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
        kTelemetryEqualAreaAuthalicInverse, isfinite(*phi_out), false);
  }
  if (e == 0.0) {
    *phi_out = asin(0.5 * q);
    return isfinite(*phi_out);
  }
  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  double sine = fmin(1.0, fmax(-1.0, q / qp));
  const double tolerance = 32.0 * DBL_EPSILON * fmax(1.0, qp);
  for (int iteration = 0; iteration < 15; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
        kTelemetryEqualAreaAuthalicInverse, iteration);
    const double residual =
        inverse_path_authalic_q(sine, e, es, inverse_e) - q;
    if (!isfinite(residual)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryEqualAreaAuthalicInverse, false, false);
    }
    if (fabs(residual) <= tolerance) {
      *phi_out = asin(sine);
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryEqualAreaAuthalicInverse, isfinite(*phi_out), false);
    }
    const double one_minus = 1.0 - es * sine * sine;
    const double step =
        residual * one_minus * one_minus * inverse_two_one_minus_es;
    if (!isfinite(step)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryEqualAreaAuthalicInverse, false, false);
    }
    sine = fmin(1.0, fmax(-1.0, sine - step));
  }
  const double residual =
      inverse_path_authalic_q(sine, e, es, inverse_e) - q;
  *phi_out = asin(sine);
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryEqualAreaAuthalicInverse,
      isfinite(*phi_out) && isfinite(residual) && fabs(residual) <= tolerance,
      false);
}

__device__ __forceinline__ bool within_ulps(double value, double target,
                                             double ulps) {
  const double scale = fmax(1.0, fmax(fabs(value), fabs(target)));
  return fabs(value - target) <= ulps * DBL_EPSILON * scale;
}

}  // namespace
