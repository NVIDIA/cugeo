// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT

// Equal Earth, Mollweide, Eckert IV, Eckert VI, and Natural Earth latitude
// and auxiliary-angle solvers. world.cu includes this header after its
// constants, parameter structures, and domain helpers, which it uses.
//
// The Eckert IV polynomial seed and its bounded Newton iteration are adapted from
// PROJ's eck4.cpp.
// Modified for cugeo-proj's prepared parameters, strided buffers, validity,
// row-status, strict outline, in-place, caller-stream, and residual contracts.
// See THIRD_PARTY_NOTICES.md.
#pragma once

#include "../../common/qualification_telemetry.cuh"
#include "../../common/runtime.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ bool solve_equal_earth_theta(double target,
                                                         double* theta_out) {
  if (target == 0.0) {
    *theta_out = 0.0;
    return true;
  }
  const double endpoint = equal_earth_polynomial(kEqualEarthThetaLimit);
  if (target == endpoint) {
    *theta_out = kEqualEarthThetaLimit;
    return true;
  }
  if (target < 0.0 || target > endpoint) return false;

  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  double theta = fmin(target / kEqualEarthA1, kEqualEarthThetaLimit);
  #pragma unroll
  for (int iteration = 0; iteration < 3; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
        kTelemetryEqualEarthThetaInverse, iteration);
    const double residual = equal_earth_polynomial(theta) - target;
    const double derivative = equal_earth_derivative(theta);
    if (!(derivative > 0.0) || !isfinite(derivative)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryEqualEarthThetaInverse, false, false);
    }
    theta = fmin(fmax(theta - residual / derivative, 0.0),
                 kEqualEarthThetaLimit);
  }
  double residual = equal_earth_polynomial(theta) - target;
  if (fabs(residual) > residual_tolerance(target)) {
    #pragma unroll
    for (int iteration = 0; iteration < 7; ++iteration) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
          kTelemetryEqualEarthThetaInverse, 3 + iteration);
      const double derivative = equal_earth_derivative(theta);
      if (!(derivative > 0.0) || !isfinite(derivative)) {
        CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
            kTelemetryEqualEarthThetaInverse, false, true);
      }
      theta = fmin(fmax(theta - residual / derivative, 0.0),
                   kEqualEarthThetaLimit);
      residual = equal_earth_polynomial(theta) - target;
      if (fabs(residual) <= residual_tolerance(target)) break;
    }
  }
  *theta_out = theta;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryEqualEarthThetaInverse,
      isfinite(theta) && isfinite(residual) &&
          fabs(residual) <= residual_tolerance(target),
      cugeo_proj_qt_iterations > 3);
}

__device__ __forceinline__ double authalic_q(double sin_phi, double e,
                                              double es) {
  if (e == 0.0) return 2.0 * sin_phi;
  const double e_sin = e * sin_phi;
  return (1.0 - es) *
         (sin_phi / (1.0 - e_sin * e_sin) + atanh(e_sin) / e);
}

// Evaluate qp-q(s) without subtracting nearly equal q values. Here
// s=sin(phi)=1-u. This keeps the inverse well-conditioned close to a pole.
__device__ __forceinline__ double authalic_q_deficit(double u, double e,
                                                      double es) {
  if (e == 0.0) return 2.0 * u;
  const double s = 1.0 - u;
  const double one_minus_es_s = 1.0 - es * s;
  const double rational =
      u * (1.0 + es * s) / ((1.0 - es) * (1.0 - es * s * s));
  const double logarithmic = atanh(e * u / one_minus_es_s) / e;
  return (1.0 - es) * (rational + logarithmic);
}

__device__ __forceinline__ double authalic_deficit_derivative(
    double u, double es) {
  const double s = 1.0 - u;
  const double denominator = 1.0 - es * s * s;
  return 2.0 * (1.0 - es) / (denominator * denominator);
}

__device__ __noinline__ bool solve_authalic_latitude_polar(
    double theta_magnitude, const WorldParameters& p, double* phi_out) {
  // sin(theta_limit)-sin(theta), evaluated as a product, retains the small
  // authalic-q deficit which direct subtraction loses near a pole.
  const double sine_deficit =
      2.0 * cos(0.5 * (kEqualEarthThetaLimit + theta_magnitude)) *
      sin(0.5 * (kEqualEarthThetaLimit - theta_magnitude));
  const double target = p.qp * kTwoOverSqrt3 * sine_deficit;
  if (target < 0.0 || target > p.qp) return false;
  if (target == p.qp) {
    *phi_out = 0.0;
    return true;
  }

  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  const double endpoint_derivative = 2.0 / (1.0 - p.es);
  double u = fmin(target / endpoint_derivative, 1.0);
  #pragma unroll
  for (int iteration = 0; iteration < 12; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
        kTelemetryWorldAuthalicPolarInverse, iteration);
    const double residual = authalic_q_deficit(u, p.e, p.es) - target;
    if (fabs(residual) <= residual_tolerance(target)) {
      const double polar_distance = 2.0 * asin(sqrt(0.5 * u));
      *phi_out = kHalfPi - polar_distance;
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryWorldAuthalicPolarInverse, isfinite(*phi_out), false);
    }
    const double derivative = authalic_deficit_derivative(u, p.es);
    if (!(derivative > 0.0) || !isfinite(derivative)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryWorldAuthalicPolarInverse, false, false);
    }
    u = fmin(fmax(u - residual / derivative, 0.0), 1.0);
  }

  const double residual = authalic_q_deficit(u, p.e, p.es) - target;
  const double polar_distance = 2.0 * asin(sqrt(0.5 * u));
  const double phi = kHalfPi - polar_distance;
  *phi_out = phi;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryWorldAuthalicPolarInverse,
      isfinite(phi) && isfinite(residual) &&
          fabs(residual) <= residual_tolerance(target),
      false);
}

__device__ __forceinline__ bool solve_authalic_latitude(
    double theta_magnitude, const WorldParameters& p, double* phi_out) {
  if (theta_magnitude == 0.0) {
    *phi_out = 0.0;
    return true;
  }
  if (theta_magnitude == kEqualEarthThetaLimit) {
    *phi_out = kHalfPi;
    return true;
  }

  // Keep ordinary rows on the short direct-q lane. The stable deficit lane
  // is reserved for the cap where q and qp become nearly equal; placing the
  // crossover above the representative 80-degree corpus also avoids mixed
  // warps executing both solvers.
  if (theta_magnitude < kEqualEarthDeficitThreshold) {
    const double sin_beta = kTwoOverSqrt3 * sin(theta_magnitude);
    if (p.e == 0.0) {
      *phi_out = asin(sin_beta);
      return isfinite(*phi_out);
    }
    const double target_q = p.qp * sin_beta;
    CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
    double sin_phi = sin_beta;
    #pragma unroll
    for (int iteration = 0; iteration < 2; ++iteration) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
          kTelemetryWorldAuthalicLatitudeInverse, iteration);
      const double one_minus = 1.0 - p.es * sin_phi * sin_phi;
      const double residual = authalic_q(sin_phi, p.e, p.es) - target_q;
      const double correction =
          residual * one_minus * one_minus / (2.0 * (1.0 - p.es));
      sin_phi = fmin(fmax(sin_phi - correction, 0.0), 1.0);
    }
    // The exact registered Equal Earth setups are terrestrial ellipsoids.
    // Two Newton corrections from authalic sine converge quadratically below
    // the public metre budget throughout this direct-q lane; the independent
    // hard-case qualifier checks the resulting geographic coordinate. Avoid
    // a third atanh evaluation whose only purpose was a much tighter internal
    // residual than the operation contract requires.
    *phi_out = asin(sin_phi);
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
        kTelemetryWorldAuthalicLatitudeInverse, isfinite(*phi_out), false);
  }

  return solve_authalic_latitude_polar(theta_magnitude, p, phi_out);
}

__device__ __forceinline__ double mollweide_equation_deficit(double u) {
  if (u >= 0.25) return 2.0 * u - sin(2.0 * u);
  const double u2 = u * u;
  return u * u2 *
         fma(u2,
             fma(u2,
                 fma(u2,
                     fma(u2,
                         fma(u2,
                             fma(u2, 32768.0 / 1307674368000.0,
                                 -8192.0 / 6227020800.0),
                             8.0 / 155925.0),
                         -4.0 / 2835.0),
                     8.0 / 315.0),
                 -4.0 / 15.0),
             4.0 / 3.0);
}

// Return theta for ordinary latitudes and u=pi/2-theta for the polar branch.
// Keeping u in its cancellation-free representation lets the caller evaluate
// the forward ordinates without subtracting two nearly equal angles.
__device__ __forceinline__ bool solve_mollweide_angle(
    double phi, double latitude_magnitude_degrees, double* angle_out) {
  if (phi == 0.0) {
    *angle_out = 0.0;
    return true;
  }
  if (latitude_magnitude_degrees == 90.0) {
    *angle_out = kHalfPi;
    return true;
  }

  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  if (latitude_magnitude_degrees > 85.0) {
    // Form the distance from the pole in the public degree representation.
    // Subtracting the already-rounded radian latitude from pi/2 loses enough
    // bits to move polar Mollweide output by several micrometres.
    const double half_distance =
        0.5 * (90.0 - latitude_magnitude_degrees) * kDegreesToRadians;
    const double target =
        2.0 * kPi * sin(half_distance) * sin(half_distance);
    double u = cbrt(0.75 * target);
    // The cbrt seed is already the leading polar asymptote. Two cubic Halley
    // corrections reach the checked fp64 residual without unrolling the old
    // sixteen-step safeguarded loop into every specialized forward kernel.
    #pragma unroll
    for (int iteration = 0; iteration < 2; ++iteration) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
          kTelemetryMollweideAngleForward, iteration);
      const double residual = mollweide_equation_deficit(u) - target;
      double sine_u;
      double cosine_u;
      sincos(u, &sine_u, &cosine_u);
      const double derivative = 4.0 * sine_u * sine_u;
      const double second_derivative = 8.0 * sine_u * cosine_u;
      const double denominator =
          2.0 * derivative * derivative - residual * second_derivative;
      u -= 2.0 * residual * derivative / denominator;
    }
    const double deficit = mollweide_equation_deficit(u);
    const double derivative = 4.0 * sin(u) * sin(u);
    *angle_out = u;
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
        kTelemetryMollweideAngleForward,
        isfinite(*angle_out) &&
            fabs(deficit - target) <=
                fmax(8.0 * DBL_EPSILON * target,
                     derivative * 8.0 * DBL_EPSILON),
        false);
  }

  const double rhs = kPi * sin(phi);
  const double tolerance = 8.0 * DBL_EPSILON * (1.0 + fabs(rhs));
  const double phi2 = phi * phi;
  // This degree-7 odd starting polynomial was least-squares fitted to the
  // defining equation on 1,000,001 uniformly spaced binary64 latitudes in
  // [0, 85 degrees].  It is only an iteration seed: the checked equation
  // residual below, rather than the polynomial error, decides acceptance.
  double theta =
      phi * fma(phi2,
                fma(phi2,
                    fma(0.007498194937461098, phi2,
                        -0.006099423468546642),
                    0.036269478467934345),
                0.7850023709669973);

  // Two Halley updates converge across the complete non-polar interval from
  // the polynomial seed.  They remove three to six sincos evaluations versus
  // the reviewed Newton loop on the representative corpus while retaining a
  // checked Newton continuation for device-libm edge cases.
  #pragma unroll
  for (int iteration = 0; iteration < 2; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(kTelemetryMollweideAngleForward,
                                           iteration);
    double sine_twice, cosine_twice;
    sincos(2.0 * theta, &sine_twice, &cosine_twice);
    const double residual = 2.0 * theta + sine_twice - rhs;
    const double derivative = 2.0 + 2.0 * cosine_twice;
    const double denominator =
        2.0 * derivative * derivative + 4.0 * residual * sine_twice;
    theta -= 2.0 * residual * derivative / denominator;
  }

  double residual = 2.0 * theta + sin(2.0 * theta) - rhs;
  if (!isfinite(theta) || theta < 0.0 || theta > kHalfPi) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryMollweideAngleForward, false,
                                        false);
  }
  if (fabs(residual) > tolerance) {
    #pragma unroll
    for (int iteration = 0; iteration < 4; ++iteration) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
          kTelemetryMollweideAngleForward, 2 + iteration);
      double sine_twice, cosine_twice;
      sincos(2.0 * theta, &sine_twice, &cosine_twice);
      residual = 2.0 * theta + sine_twice - rhs;
      const double derivative = 2.0 + 2.0 * cosine_twice;
      if (!(derivative > 0.0) || !isfinite(derivative)) {
        CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
            kTelemetryMollweideAngleForward, false, true);
      }
      theta -= residual / derivative;
      if (fabs(residual) <= tolerance) break;
    }
    residual = 2.0 * theta + sin(2.0 * theta) - rhs;
  }
  *angle_out = theta;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryMollweideAngleForward,
      isfinite(theta) && isfinite(residual) && fabs(residual) <= tolerance,
      cugeo_proj_qt_iterations > 2);
}

__device__ __forceinline__ bool solve_eckert4_theta(double phi,
                                                     double* theta_out,
                                                     bool* fallback_out) {
  if (phi == 0.0) {
    *theta_out = 0.0;
    *fallback_out = false;
    return true;
  }
  if (phi == kHalfPi) {
    *theta_out = kHalfPi;
    *fallback_out = true;
    return true;
  }

  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  // The selected PROJ operation has an observable bounded-solver contract:
  // use its polynomial seed, make at most six Newton corrections, and map an
  // exhausted solve to the Eckert IV polar fallback. Continuing toward the
  // mathematical root changes valid PROJ output by hundreds of metres in the
  // final ~0.005 degrees of latitude.
  // Explicit round-to-nearest operations preserve the reference expression
  // boundaries instead of letting the device compiler contract a different
  // subset into FMAs.  The solver becomes extremely ill-conditioned before
  // the fallback, where a one-ULP theta difference moves easting by microns.
  const double phi2 = __dmul_rn(phi, phi);
  const double seed_inner =
      __dadd_rn(0.0218849, __dmul_rn(phi2, 0.00826809));
  const double seed_scale =
      __dadd_rn(0.895168, __dmul_rn(phi2, seed_inner));
  double theta = __dmul_rn(phi, seed_scale);
  const double rhs = __dmul_rn(kEckert4P, sin(phi));
  bool converged = false;
  #pragma unroll
  for (int iteration = 0; iteration < 6; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(kTelemetryEckert4ThetaForward,
                                           iteration);
    double sine_theta, cosine_theta;
    sincos(theta, &sine_theta, &cosine_theta);
    const double cosine_plus_two = __dadd_rn(cosine_theta, 2.0);
    const double numerator = __dsub_rn(
        __dadd_rn(theta, __dmul_rn(sine_theta, cosine_plus_two)), rhs);
    const double denominator = __dsub_rn(
        __dadd_rn(1.0, __dmul_rn(cosine_theta, cosine_plus_two)),
        __dmul_rn(sine_theta, sine_theta));
    const double correction = __ddiv_rn(numerator, denominator);
    theta = __dsub_rn(theta, correction);
    if (fabs(correction) < 1e-7) {
      converged = true;
      break;
    }
  }
  *fallback_out = !converged;
  *theta_out = converged ? theta : kHalfPi;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryEckert4ThetaForward,
                                      isfinite(*theta_out), !converged);
}

// Evaluate the Eckert IV polar deficit
//   C_p - (theta + sin(theta)cos(theta) + 2sin(theta))
// with u = pi/2-theta, without subtracting nearly equal values.
__device__ __forceinline__ double eckert4_polar_deficit(double u) {
  const double u2 = u * u;
  const double odd_deficit =
      u < 0.01
          ? u * u2 *
                fma(u2,
                    fma(u2, fma(-2.0 / 2835.0, u2, 4.0 / 315.0),
                        -2.0 / 15.0),
                    2.0 / 3.0)
          : u - 0.5 * sin(2.0 * u);
  const double sine_half = sin(0.5 * u);
  return odd_deficit + 4.0 * sine_half * sine_half;
}

__device__ __forceinline__ bool solve_eckert6_theta(double phi,
                                                     double* theta_out,
                                                     double* sine_out,
                                                     double* cosine_out) {
  if (phi == 0.0 || phi == kHalfPi) {
    *theta_out = phi;
    *sine_out = phi == 0.0 ? 0.0 : 1.0;
    *cosine_out = phi == 0.0 ? 1.0 : 0.0;
    return true;
  }
  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  const double rhs = kEckert6P * sin(phi);
  double theta = phi;
  #pragma unroll
  for (int iteration = 0; iteration < 10; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(kTelemetryEckert6ThetaForward,
                                           iteration);
    double sine_theta, cosine_theta;
    sincos(theta, &sine_theta, &cosine_theta);
    const double residual = theta + sine_theta - rhs;
    if (fabs(residual) <= residual_tolerance(rhs)) {
      *theta_out = theta;
      *sine_out = sine_theta;
      *cosine_out = cosine_theta;
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryEckert6ThetaForward, true,
                                          false);
    }
    const double derivative = 1.0 + cosine_theta;
    if (!(derivative >= 1.0) || !isfinite(derivative)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryEckert6ThetaForward, false,
                                          false);
    }
    theta -= residual / derivative;
    if (!isfinite(theta) || theta < 0.0 || theta > kHalfPi) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryEckert6ThetaForward, false,
                                          false);
    }
  }
  double sine_theta;
  double cosine_theta;
  sincos(theta, &sine_theta, &cosine_theta);
  const double residual = theta + sine_theta - rhs;
  *theta_out = theta;
  *sine_out = sine_theta;
  *cosine_out = cosine_theta;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryEckert6ThetaForward,
      isfinite(theta) && isfinite(residual) &&
          fabs(residual) <= residual_tolerance(rhs),
      false);
}

__host__ __device__ __forceinline__ double natural_x_scale(double phi) {
  constexpr double a0 = 0.8707;
  constexpr double a1 = -0.131979;
  constexpr double a2 = -0.013791;
  constexpr double a3 = 0.003971;
  constexpr double a4 = -0.001529;
  const double p2 = phi * phi;
  const double p4 = p2 * p2;
  return fma(p2, fma(p2, fma(p4 * p2, fma(a4, p2, a3), a2), a1),
             a0);
}

__host__ __device__ __forceinline__ double natural_y(double phi) {
  constexpr double b0 = 1.007226;
  constexpr double b1 = 0.015085;
  constexpr double b2 = -0.044475;
  constexpr double b3 = 0.028874;
  constexpr double b4 = -0.005916;
  const double p2 = phi * phi;
  const double p4 = p2 * p2;
  const double scale =
      fma(p2, fma(p4, fma(p2, fma(b4, p2, b3), b2), b1), b0);
  return phi * scale;
}

__device__ __forceinline__ void natural_residual_derivative(
    double phi, double target, double* residual_out, double* derivative_out) {
  constexpr double b0 = 1.007226;
  constexpr double b1 = 0.015085;
  constexpr double b2 = -0.044475;
  constexpr double b3 = 0.028874;
  constexpr double b4 = -0.005916;
  const double p2 = phi * phi;
  const double p4 = p2 * p2;
  const double shared = fma(b4, p2, b3);
  const double scale =
      fma(p2, fma(p4, fma(p2, shared, b2), b1), b0);
  *residual_out = fma(phi, scale, -target);
  *derivative_out =
      fma(p2,
          fma(p4,
              fma(p2, fma(11.0 * b4, p2, 9.0 * b3), 7.0 * b2),
              3.0 * b1),
          b0);
}

__device__ __forceinline__ double natural_derivative(double phi) {
  constexpr double b0 = 1.007226;
  constexpr double b1 = 0.015085;
  constexpr double b2 = -0.044475;
  constexpr double b3 = 0.028874;
  constexpr double b4 = -0.005916;
  const double p2 = phi * phi;
  const double p4 = p2 * p2;
  return fma(p2,
             fma(p4,
                 fma(p2, fma(11.0 * b4, p2, 9.0 * b3), 7.0 * b2),
                 3.0 * b1),
             b0);
}

__device__ __forceinline__ double natural_second_derivative(double phi) {
  constexpr double b1 = 0.015085;
  constexpr double b2 = -0.044475;
  constexpr double b3 = 0.028874;
  constexpr double b4 = -0.005916;
  const double p2 = phi * phi;
  const double p4 = p2 * p2;
  return phi *
         fma(p4, fma(p2, fma(110.0 * b4, p2, 72.0 * b3), 42.0 * b2),
             6.0 * b1);
}

__device__ __forceinline__ bool solve_natural_latitude(double target,
                                                        double* phi_out) {
  if (target == 0.0) {
    *phi_out = 0.0;
    return true;
  }
  const double endpoint = natural_y(kHalfPi);
  if (target == endpoint) {
    *phi_out = kHalfPi;
    return true;
  }
  if (target < 0.0 || target > endpoint) return false;

  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  double phi = target;
  if (target > 1.3) {
    // In the polar interval, invert the endpoint's quadratic Taylor model for
    // a seed which remains on the physical branch. This avoids distributing
    // the sparse slow Newton rows across every warp of a representative
    // corpus. The exact residual check below still owns acceptance.
    const double endpoint_derivative = natural_derivative(kHalfPi);
    const double endpoint_second_derivative =
        natural_second_derivative(kHalfPi);
    const double deficit = endpoint - target;
    const double discriminant =
        fma(-2.0 * endpoint_second_derivative, deficit,
            endpoint_derivative * endpoint_derivative);
    const double polar_distance =
        2.0 * deficit / (endpoint_derivative + sqrt(discriminant));
    phi = kHalfPi - polar_distance;
  }
  // Four coherent Newton steps cover the full interval from the two bounded
  // seeds, so the hot lane needs no per-step clamp or derivative branch. The
  // checked continuation remains as a numerical safety net.
  #pragma unroll
  for (int iteration = 0; iteration < 4; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(kTelemetryNaturalLatitudeInverse,
                                           iteration);
    double residual;
    double derivative;
    natural_residual_derivative(phi, target, &residual, &derivative);
    phi -= residual / derivative;
  }
  double residual = natural_y(phi) - target;
  if (!isfinite(phi) || phi < 0.0 || phi > kHalfPi) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryNaturalLatitudeInverse,
                                        false, false);
  }
  if (fabs(residual) > residual_tolerance(target)) {
    // The hard rows are sparse in a representative corpus but distributed
    // across nearly every warp. One bounded Halley correction converges those
    // rows without making their warps replay multiple checked Newton steps.
    const double derivative = natural_derivative(phi);
    const double second_derivative = natural_second_derivative(phi);
    const double denominator =
        fma(-residual, second_derivative,
            2.0 * derivative * derivative);
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(kTelemetryNaturalLatitudeInverse,
                                           4);
    if (!(denominator > 0.0) || !isfinite(denominator)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryNaturalLatitudeInverse,
                                          false, true);
    }
    phi -= 2.0 * residual * derivative / denominator;
    residual = natural_y(phi) - target;

    #pragma unroll
    for (int iteration = 0; iteration < 5; ++iteration) {
      if (fabs(residual) <= residual_tolerance(target)) break;
      CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
          kTelemetryNaturalLatitudeInverse, 5 + iteration);
      const double continuation_derivative = natural_derivative(phi);
      if (!(continuation_derivative > 0.0) ||
          !isfinite(continuation_derivative)) {
        CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryNaturalLatitudeInverse,
                                            false, true);
      }
      phi -= residual / continuation_derivative;
      residual = natural_y(phi) - target;
    }
  }
  *phi_out = phi;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryNaturalLatitudeInverse,
      isfinite(phi) && phi >= 0.0 && phi <= kHalfPi && isfinite(residual) &&
          fabs(residual) <= residual_tolerance(target),
      cugeo_proj_qt_iterations > 4);
}

}  // namespace
