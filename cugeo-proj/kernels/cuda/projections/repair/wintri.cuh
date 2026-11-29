// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Winkel Tripel row functions, inverse solvers, and small-batch inverse
// kernel. repair.cu includes this header after its parameter structures, row
// results, and domain helpers, which it uses.
//
// The equations are independently implemented from EPSG method 9809 and the
// projection behavior documented by PROJ 9.4.0. The bounded Winkel inverse is
// derived from the projection's analytic Jacobian. PROJ was reviewed as a
// behavioral and performance reference.
#pragma once

#include "../../common/qualification_telemetry.cuh"
#include "../../common/runtime.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

struct WintriEvaluation {
  double x;
  double y;
  double j11;
  double j12;
  double j21;
  double j22;
  double cos_phi;
};

__device__ __forceinline__ bool wintri_forward_map(
    double lambda, double phi, const WintriParameters& p, double* x,
    double* y) {
  double sin_phi, cos_phi;
  double sin_half_lambda, cos_half_lambda;
  sincos(phi, &sin_phi, &cos_phi);
  sincos(0.5 * lambda, &sin_half_lambda, &cos_half_lambda);
  const double d = cos_phi * cos_half_lambda;
  double chord = fma(-cos_phi, cos_half_lambda, 1.0);
  if (chord < 0.0) {
    if (chord < -8.0 * DBL_EPSILON) return false;
    chord = 0.0;
  }
  double B;
  if (chord <= 0.501 * p.series_alpha_squared) {
    // Direct series for acos(d)/sqrt(1-d^2), expressed in chord=1-d.
    // It stays well-conditioned when d rounds to one and avoids reconstructing
    // alpha on the forward-only path.
    B = fma(
        chord,
        fma(chord,
            fma(chord,
                fma(chord, fma(chord, 8.0 / 693.0, 8.0 / 315.0),
                    2.0 / 35.0),
                2.0 / 15.0),
            1.0 / 3.0),
        1.0);
  } else {
    const double alpha = acos(d);
    const double sin_alpha = sin(alpha);
    if (!(sin_alpha > 0.0)) return false;
    B = alpha / sin_alpha;
  }
  *x = 0.5 * lambda * p.cos_lat1 + cos_phi * sin_half_lambda * B;
  *y = 0.5 * (phi + sin_phi * B);
  return isfinite(*x) && isfinite(*y);
}

__device__ __forceinline__ bool wintri_evaluate_with_phi_trig(
    double lambda, double phi, double sin_phi, double cos_phi,
    const WintriParameters& p, WintriEvaluation* value) {
  double sin_half_lambda, cos_half_lambda;
  sincos(0.5 * lambda, &sin_half_lambda, &cos_half_lambda);
  const double d = cos_phi * cos_half_lambda;
  double s2 = 0.5 * (1.0 - d);
  const bool small_candidate =
      s2 <= 0.26 * p.series_alpha_squared;
  // Near the origin use the haversine identity to avoid cancellation. The
  // general path retains acos/sin, which is accurate away from zero and avoids
  // the two square roots needed by the haversine reconstruction.
  if (small_candidate) {
    const double sin_half_phi = sin(0.5 * phi);
    const double sin_quarter_lambda = sin(0.25 * lambda);
    s2 = fma(sin_half_phi, sin_half_phi,
             cos_phi * sin_quarter_lambda * sin_quarter_lambda);
  }
  if (s2 < 0.0 || s2 > 1.0) {
    const double excess = s2 < 0.0 ? -s2 : s2 - 1.0;
    if (excess > 8.0 * DBL_EPSILON) return false;
    s2 = fmin(1.0, fmax(0.0, s2));
  }

  const double alpha =
      small_candidate ? 2.0 * asin(sqrt(s2)) : acos(d);
  const double t = alpha * alpha;
  double B;
  double G;
  if (t <= p.series_alpha_squared) {
    B = fma(
        t,
        fma(t,
            fma(t,
                fma(t, fma(t, 73.0 / 3421440.0, 127.0 / 604800.0),
                    31.0 / 15120.0),
                7.0 / 360.0),
            1.0 / 6.0),
        1.0);
    G = fma(
        t,
        fma(t,
            fma(t,
                fma(t,
                    fma(t, 2764.0 / 19348875.0, 2.0 / 2079.0),
                    4.0 / 675.0),
                2.0 / 63.0),
            2.0 / 15.0),
        1.0 / 3.0);
  } else {
    const double sin_alpha = small_candidate
                                 ? 2.0 * sqrt(s2 * (1.0 - s2))
                                 : sqrt((1.0 - d) * (1.0 + d));
    if (!(sin_alpha > 0.0)) return false;
    B = alpha / sin_alpha;
    G = (sin_alpha - alpha * d) /
        (sin_alpha * sin_alpha * sin_alpha);
  }

  const double cos_phi_sin_half = cos_phi * sin_half_lambda;
  const double sin_phi_sin_half = sin_phi * sin_half_lambda;
  value->x = 0.5 * lambda * p.cos_lat1 + cos_phi_sin_half * B;
  value->y = 0.5 * (phi + sin_phi * B);
  value->j11 =
      0.5 * (p.cos_lat1 + d * B +
             cos_phi_sin_half * cos_phi_sin_half * G);
  value->j12 = sin_phi_sin_half * (d * G - B);
  value->j21 = 0.25 * sin_phi_sin_half * cos_phi * G;
  value->j22 =
      0.5 * (1.0 + cos_phi * B +
             sin_phi * sin_phi * cos_half_lambda * G);
  value->cos_phi = cos_phi;
  // All consumers either pass the result through wintri_correction, whose
  // residual/determinant/norm checks cover every field, or explicitly reject
  // a non-finite residual/J22 before use.
  return true;
}

__device__ __forceinline__ bool wintri_evaluate(
    double lambda, double phi, const WintriParameters& p,
    WintriEvaluation* value) {
  double sin_phi;
  double cos_phi;
  sincos(phi, &sin_phi, &cos_phi);
  return wintri_evaluate_with_phi_trig(lambda, phi, sin_phi, cos_phi, p,
                                       value);
}

__device__ __forceinline__ bool wintri_correction(
    const WintriEvaluation& value, double target_x, double target_y,
    const WintriParameters& p, double* delta_lambda, double* delta_phi,
    double* residual_squared, bool* converged_without_divide) {
  *converged_without_divide = false;
  const double residual_x = value.x - target_x;
  const double residual_y = value.y - target_y;
  const double determinant =
      fma(value.j11, value.j22, -value.j12 * value.j21);
  *residual_squared =
      fma(residual_x, residual_x, residual_y * residual_y);
  // On the principal box B<=pi/2 and G<=1, so the analytic bounds on the
  // four Jacobian entries give ||J||_F^2 < 14. Requiring the determinant
  // against that upper bound is conservative relative to the requested
  // pointwise condition and removes four products from every Newton step.
  if (!isfinite(determinant) ||
      fabs(determinant) <= 14.0 * p.minimum_relative_determinant ||
      !isfinite(*residual_squared)) {
    return false;
  }
  const double numerator_lambda =
      residual_x * value.j22 - residual_y * value.j12;
  const double numerator_phi =
      value.j11 * residual_y - value.j21 * residual_x;
  const double residual_limit = p.normalized_residual_budget;
  if (*residual_squared <= residual_limit * residual_limit) {
    const double metric_numerator_squared =
        fma(numerator_phi, numerator_phi,
            value.cos_phi * value.cos_phi * numerator_lambda *
                numerator_lambda);
    const double correction_limit = p.normalized_correction_budget;
    const double scaled_limit_squared =
        correction_limit * correction_limit * determinant * determinant;
    // Stay on the divided path within a small rounding envelope of the
    // threshold. Away from it, comparing the correction numerator with the
    // determinant-scaled budget is algebraically equivalent and removes the
    // dependent fp64 divide from converged hot rows.
    if (isfinite(metric_numerator_squared) &&
        metric_numerator_squared <=
            (1.0 - 64.0 * DBL_EPSILON) * scaled_limit_squared) {
      *converged_without_divide = true;
      return true;
    }
  }
  const double inverse_determinant = 1.0 / determinant;
  *delta_lambda = numerator_lambda * inverse_determinant;
  *delta_phi = numerator_phi * inverse_determinant;
  return isfinite(*delta_lambda) && isfinite(*delta_phi);
}

__device__ __forceinline__ bool wintri_residual_converged(
    double residual_squared, double delta_lambda, double delta_phi,
    double cosine_phi, const WintriParameters& p) {
  const double residual_limit = p.normalized_residual_budget;
  const double correction_limit = p.normalized_correction_budget;
  if (residual_squared > residual_limit * residual_limit) return false;
  const double metric_correction_squared =
      fma(delta_phi, delta_phi,
          cosine_phi * cosine_phi * delta_lambda * delta_lambda);
  return metric_correction_squared <= correction_limit * correction_limit;
}

__device__ __forceinline__ bool wintri_converged(
    const WintriEvaluation& value, double target_x, double target_y,
    const WintriParameters& p) {
  double delta_lambda;
  double delta_phi;
  double residual_squared;
  bool converged_without_divide;
  if (!wintri_correction(value, target_x, target_y, p, &delta_lambda,
                         &delta_phi, &residual_squared,
                         &converged_without_divide)) {
    return false;
  }
  if (converged_without_divide) return true;
  return wintri_residual_converged(residual_squared, delta_lambda, delta_phi,
                                   value.cos_phi, p);
}

__device__ __forceinline__ void wintri_cap_newton_delta(double* delta_lambda,
                                                         double* delta_phi) {
  const double infinity_norm = fmax(fabs(*delta_lambda), fabs(*delta_phi));
  if (infinity_norm > 0.5) {
    const double scale = 0.5 / infinity_norm;
    *delta_lambda *= scale;
    *delta_phi *= scale;
  }
}

__device__ __forceinline__ bool wintri_snap_solver_box(
    double* lambda, double* phi, const WintriParameters& p) {
  const double tolerance =
      fmax(p.normalized_residual_budget, p.normalized_correction_budget);
  if (*lambda < 0.0) {
    if (*lambda < -tolerance) return false;
    *lambda = 0.0;
  } else if (*lambda > kPi) {
    if (*lambda - kPi > tolerance) return false;
    *lambda = kPi;
  }
  if (*phi < 0.0) {
    if (*phi < -tolerance) return false;
    *phi = 0.0;
  } else if (*phi > kHalfPi) {
    if (*phi - kHalfPi > tolerance) return false;
    *phi = kHalfPi;
  }
  return true;
}

__device__ __forceinline__ bool wintri_inverse_cold(
    double target_x, double target_y, const WintriParameters& p,
    double* lambda, double* phi, WintriEvaluation* current) {
  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  constexpr double kFactors[] = {1.0, 0.5, 0.25, 0.125, 0.0625};
  #pragma unroll 1
  for (int iteration = 0; iteration < 8; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(kTelemetryWintriColdInverse,
                                           iteration);
    double delta_lambda;
    double delta_phi;
    double residual_squared;
    bool converged_without_divide;
    if (!wintri_correction(*current, target_x, target_y, p, &delta_lambda,
                           &delta_phi, &residual_squared,
                           &converged_without_divide)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriColdInverse, false,
                                          false);
    }
    if (converged_without_divide) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriColdInverse, true,
                                          false);
    }
    if (wintri_residual_converged(residual_squared, delta_lambda, delta_phi,
                                  current->cos_phi, p)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriColdInverse, true,
                                          false);
    }
    wintri_cap_newton_delta(&delta_lambda, &delta_phi);

    bool accepted = false;
    WintriEvaluation candidate{};
    double next_lambda = *lambda;
    double next_phi = *phi;
    #pragma unroll
    for (int trial = 0; trial < 5; ++trial) {
      next_lambda = *lambda - kFactors[trial] * delta_lambda;
      next_phi = *phi - kFactors[trial] * delta_phi;
      if (!wintri_snap_solver_box(&next_lambda, &next_phi, p) ||
          !wintri_evaluate(next_lambda, next_phi, p, &candidate)) {
        continue;
      }
      const double candidate_x = candidate.x - target_x;
      const double candidate_y = candidate.y - target_y;
      const double candidate_residual =
          fma(candidate_x, candidate_x, candidate_y * candidate_y);
      if (candidate_residual < residual_squared) {
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriColdInverse, false,
                                          false);
    }
    *lambda = next_lambda;
    *phi = next_phi;
    *current = candidate;
  }
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryWintriColdInverse,
      wintri_converged(*current, target_x, target_y, p), false);
}

__device__ __forceinline__ bool wintri_inverse_antimeridian(
    double target_x, double target_y, const WintriParameters& p, double* phi,
    WintriEvaluation* current) {
  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  double lower = 0.0;
  double upper = kHalfPi;
  *phi = fmin(fmax(*phi, lower), upper);
  #pragma unroll 1
  for (int iteration = 0; iteration < 8; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
        kTelemetryWintriAntimeridianInverse, iteration);
    if (!wintri_evaluate(kPi, *phi, p, current)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryWintriAntimeridianInverse, false, false);
    }
    if (wintri_converged(*current, target_x, target_y, p)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryWintriAntimeridianInverse, true, false);
    }
    const double residual_y = current->y - target_y;
    if (!isfinite(residual_y) || !isfinite(current->j22) ||
        !(current->j22 > 0.0)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryWintriAntimeridianInverse, false, false);
    }
    if (residual_y > 0.0)
      upper = *phi;
    else
      lower = *phi;
    double candidate = *phi - residual_y / current->j22;
    if (!isfinite(candidate) || !(candidate > lower && candidate < upper)) {
      candidate = lower + 0.5 * (upper - lower);
    }
    *phi = candidate;
  }
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryWintriAntimeridianInverse,
      wintri_evaluate(kPi, *phi, p, current) &&
          wintri_converged(*current, target_x, target_y, p),
      false);
}

template <bool AllowCold>
__device__ __forceinline__ bool wintri_inverse_general(
    double target_x, double target_y, const WintriParameters& p,
    double* lambda, double* phi) {
  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  double solve_phi = target_y;
  double initial_sin_phi;
  double initial_cos_phi;
  sincos(solve_phi, &initial_sin_phi, &initial_cos_phi);
  double solve_lambda =
      fmin(kPi, 2.0 * target_x / (p.cos_lat1 + initial_cos_phi));
  WintriEvaluation current{};
  if (!wintri_evaluate_with_phi_trig(solve_lambda, solve_phi, initial_sin_phi,
                                     initial_cos_phi, p, &current)) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriGeneralInverse, false,
                                        false);
  }

  bool needs_cold = false;
  #pragma unroll
  for (int iteration = 0; iteration < 4; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(kTelemetryWintriGeneralInverse,
                                           iteration);
    double delta_lambda;
    double delta_phi;
    double residual_squared;
    bool converged_without_divide;
    if (!wintri_correction(current, target_x, target_y, p, &delta_lambda,
                           &delta_phi, &residual_squared,
                           &converged_without_divide)) {
      needs_cold = true;
      break;
    }
    if (converged_without_divide) {
      *lambda = solve_lambda;
      *phi = solve_phi;
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriGeneralInverse, true,
                                          false);
    }
    if (wintri_residual_converged(residual_squared, delta_lambda, delta_phi,
                                  current.cos_phi, p)) {
      *lambda = solve_lambda;
      *phi = solve_phi;
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriGeneralInverse, true,
                                          false);
    }
    wintri_cap_newton_delta(&delta_lambda, &delta_phi);
    double next_lambda = solve_lambda - delta_lambda;
    double next_phi = solve_phi - delta_phi;
    if (!wintri_snap_solver_box(&next_lambda, &next_phi, p) ||
        !wintri_evaluate(next_lambda, next_phi, p, &current)) {
      needs_cold = true;
      break;
    }
    const double candidate_x = current.x - target_x;
    const double candidate_y = current.y - target_y;
    const double candidate_residual =
        fma(candidate_x, candidate_x, candidate_y * candidate_y);
    if (!(candidate_residual < residual_squared)) {
      needs_cold = true;
      break;
    }
    solve_lambda = next_lambda;
    solve_phi = next_phi;
  }

  if (!needs_cold && wintri_converged(current, target_x, target_y, p)) {
    *lambda = solve_lambda;
    *phi = solve_phi;
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriGeneralInverse, true,
                                        false);
  }
  if constexpr (!AllowCold) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriGeneralInverse, false,
                                        false);
  } else {
    // A rejected candidate may have overwritten the cached evaluation while
    // the accepted coordinates remain unchanged.
    if (needs_cold &&
        !wintri_evaluate(solve_lambda, solve_phi, p, &current)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriGeneralInverse,
                                          false, true);
    }
    if (!wintri_inverse_cold(target_x, target_y, p, &solve_lambda,
                             &solve_phi, &current)) {
      // The antimeridian is a closed boundary of the principal branch. A
      // projected oracle value can lie a few ulps outside the unconstrained
      // Newton optimum even though the exact boundary solution is valid.
      if (!wintri_inverse_antimeridian(target_x, target_y, p, &solve_phi,
                                       &current)) {
        CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriGeneralInverse,
                                            false, true);
      }
      solve_lambda = kPi;
    }
  }
  *lambda = solve_lambda;
  *phi = solve_phi;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryWintriGeneralInverse, true,
                                      true);
}

__device__ __forceinline__ RowResult wintri_forward_row(
    double lon, double lat, const WintriParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p)) return static_cast<RowResult>(
        cugeo_proj_geographic_bound_status(lon, lat));
  const double lambda = normalized_delta_longitude(lon, p.lam0);
  const double phi = lat * kDegreesToRadians;

  double local_x;
  double local_y;
  if (lambda == 0.0) {
    local_x = copysign(0.0, lambda);
    local_y = phi;
  } else if (phi == 0.0) {
    local_x = 0.5 * lambda * (1.0 + p.cos_lat1);
    local_y = copysign(0.0, phi);
  } else if (fabs(phi) == kHalfPi) {
    local_x = 0.5 * lambda * p.cos_lat1;
    local_y = phi;
  } else {
    if (!wintri_forward_map(lambda, phi, p, &local_x, &local_y)) {
      return RowResult::kNumericalFailure;
    }
  }
  const double x = fma(p.a, local_x, p.x0);
  const double y = fma(p.a, local_y, p.y0);
  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

template <bool AllowCold, bool Canonical = false>
__device__ __forceinline__ RowResult wintri_inverse_row(
    double x, double y, const WintriParameters& p, double* out_lon,
    double* out_lat) {
  if constexpr (Canonical) {
    if (x < p.inverse_x_min || x > p.inverse_x_max ||
        y < p.inverse_y_min || y > p.inverse_y_max) {
      return RowResult::kOutsideLimits;
    }
  } else if (!projected_domain(x, y, p)) {
    return RowResult::kOutsideLimits;
  }
  double target_x = (x - p.x0) * p.inverse_a;
  double target_y = (y - p.y0) * p.inverse_a;
  if (!isfinite(target_x) || !isfinite(target_y)) {
    return RowResult::kNumericalFailure;
  }
  double absolute_x = fabs(target_x);
  double absolute_y = fabs(target_y);
  const double maximum_x = p.maximum_x;
  if (absolute_y > kHalfPi) {
    return RowResult::kOutsideLimits;
  }
  if (absolute_x > maximum_x) {
    return RowResult::kOutsideLimits;
  }

  double lambda;
  double phi;
  // Treat a longitude correction consuming at most one eighth of the
  // normalized projected-residual allocation as the central meridian.  This
  // is the same conservative shortcut used by the canonical small-batch path
  // and avoids a full Newton solve for subnormal axis-adjacent inputs.
  if (absolute_x <= 0.125 * p.normalized_residual_budget) {
    lambda = copysign(0.0, target_x);
    phi = target_y;
  } else if (target_y == 0.0) {
    lambda = 2.0 * target_x / (1.0 + p.cos_lat1);
    phi = copysign(0.0, target_y);
  } else if (absolute_y == kHalfPi) {
    const double polar_maximum_x = 0.5 * kPi * p.cos_lat1;
    if (absolute_x > polar_maximum_x) {
      return RowResult::kOutsideLimits;
    }
    lambda = 2.0 * target_x / p.cos_lat1;
    phi = copysign(kHalfPi, target_y);
  } else {
    double solve_lambda;
    double solve_phi;
    if (!wintri_inverse_general<AllowCold>(absolute_x, absolute_y, p,
                                           &solve_lambda, &solve_phi)) {
      return RowResult::kNumericalFailure;
    }
    lambda = copysign(solve_lambda, target_x);
    phi = copysign(solve_phi, target_y);
  }

  double lon;
  double lat;
  if constexpr (Canonical) {
    lon = lambda * kRadiansToDegrees;
    lat = phi * kRadiansToDegrees;
  } else {
    lon = snap_boundary(represented_longitude(lambda, p), p.forward_lon_min,
                        p.forward_lon_max);
    lat = snap_boundary(phi * kRadiansToDegrees, p.forward_lat_min,
                        p.forward_lat_max);
    if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
  }
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

__device__ __forceinline__ bool wintri_fast_evaluate(
    double lambda, double phi, const WintriParameters& p,
    WintriEvaluation* value) {
  double sin_phi;
  double cos_phi;
  double sin_half_lambda;
  double cos_half_lambda;
  sincos(phi, &sin_phi, &cos_phi);
  sincos(0.5 * lambda, &sin_half_lambda, &cos_half_lambda);
  const double d = fmin(fmax(cos_phi * cos_half_lambda, -1.0), 1.0);
  const double alpha = acos(d);
  const double alpha_squared = alpha * alpha;
  double B;
  double G;
  if (alpha_squared <= p.series_alpha_squared) {
    B = fma(
        alpha_squared,
        fma(alpha_squared,
            fma(alpha_squared,
                fma(alpha_squared,
                    fma(alpha_squared, 73.0 / 3421440.0,
                        127.0 / 604800.0),
                    31.0 / 15120.0),
                7.0 / 360.0),
            1.0 / 6.0),
        1.0);
    G = fma(
        alpha_squared,
        fma(alpha_squared,
            fma(alpha_squared,
                fma(alpha_squared,
                    fma(alpha_squared, 2764.0 / 19348875.0,
                        2.0 / 2079.0),
                    4.0 / 675.0),
                2.0 / 63.0),
            2.0 / 15.0),
        1.0 / 3.0);
  } else {
    const double sin_alpha = sqrt((1.0 - d) * (1.0 + d));
    if (!(sin_alpha > 0.0)) return false;
    B = alpha / sin_alpha;
    G = (sin_alpha - alpha * d) /
        (sin_alpha * sin_alpha * sin_alpha);
  }
  const double cos_phi_sin_half = cos_phi * sin_half_lambda;
  const double sin_phi_sin_half = sin_phi * sin_half_lambda;
  value->x = 0.5 * lambda * p.cos_lat1 + cos_phi_sin_half * B;
  value->y = 0.5 * (phi + sin_phi * B);
  value->j11 =
      0.5 * (p.cos_lat1 + d * B +
             cos_phi_sin_half * cos_phi_sin_half * G);
  value->j12 = sin_phi_sin_half * (d * G - B);
  value->j21 = 0.25 * sin_phi_sin_half * cos_phi * G;
  value->j22 =
      0.5 * (1.0 + cos_phi * B +
             sin_phi * sin_phi * cos_half_lambda * G);
  value->cos_phi = cos_phi;
  return true;
}

__device__ __forceinline__ RowResult wintri_inverse_fast_row(
    double x, double y, const WintriParameters& p, double* out_lon,
    double* out_lat) {
  if (x < p.inverse_x_min || x > p.inverse_x_max || y < p.inverse_y_min ||
      y > p.inverse_y_max) {
    return RowResult::kOutsideLimits;
  }
  double target_x = (x - p.x0) * p.inverse_a;
  double target_y = (y - p.y0) * p.inverse_a;
  if (!isfinite(target_x) || !isfinite(target_y)) {
    return RowResult::kNumericalFailure;
  }
  double absolute_x = fabs(target_x);
  double absolute_y = fabs(target_y);
  if (absolute_y > kHalfPi) {
    return RowResult::kOutsideLimits;
  }
  if (absolute_x > p.maximum_x) {
    return RowResult::kOutsideLimits;
  }
  if (absolute_x <= 0.125 * p.normalized_residual_budget) {
    *out_lon = copysign(0.0, target_x);
    *out_lat = target_y * kRadiansToDegrees;
    return RowResult::kOk;
  }
  if (target_y == 0.0) {
    *out_lon =
        2.0 * target_x / (1.0 + p.cos_lat1) * kRadiansToDegrees;
    *out_lat = copysign(0.0, target_y);
    return RowResult::kOk;
  }
  if (absolute_y == kHalfPi) {
    const double polar_maximum_x = 0.5 * kPi * p.cos_lat1;
    if (absolute_x > polar_maximum_x) {
      return RowResult::kOutsideLimits;
    }
    *out_lon = 2.0 * target_x / p.cos_lat1 * kRadiansToDegrees;
    *out_lat = copysign(90.0, target_y);
    return RowResult::kOk;
  }

  double solve_phi = absolute_y;
  const unsigned active_rows = __activemask();
  const bool coherent_polar_batch =
      __all_sync(active_rows, absolute_y > 1.4);
  if (coherent_polar_batch && absolute_x > 0.5) {
    double sine_seed;
    double cosine_seed;
    sincos(solve_phi, &sine_seed, &cosine_seed);
    const double residual =
        0.5 * (solve_phi + kHalfPi * sine_seed) - absolute_y;
    const double derivative = 0.5 * (1.0 + kHalfPi * cosine_seed);
    solve_phi -= residual / derivative;
  }
  const double initial_cos_phi = cos(solve_phi);
  double solve_lambda =
      fmin(kPi, 2.0 * absolute_x / (p.cos_lat1 + initial_cos_phi));
  WintriEvaluation current{};
  if (!wintri_fast_evaluate(solve_lambda, solve_phi, p, &current)) {
    return RowResult::kNumericalFailure;
  }
  #pragma unroll
  for (int iteration = 0; iteration < 5; ++iteration) {
    double delta_lambda;
    double delta_phi;
    double residual_squared;
    bool converged_without_divide;
    if (!wintri_correction(current, absolute_x, absolute_y, p, &delta_lambda,
                           &delta_phi, &residual_squared,
                           &converged_without_divide)) {
      return RowResult::kNumericalFailure;
    }
    if (converged_without_divide ||
        wintri_residual_converged(residual_squared, delta_lambda, delta_phi,
                                  current.cos_phi, p)) {
      *out_lon = copysign(solve_lambda * kRadiansToDegrees, target_x);
      *out_lat = copysign(solve_phi * kRadiansToDegrees, target_y);
      return RowResult::kOk;
    }
    if (iteration == 4) break;
    wintri_cap_newton_delta(&delta_lambda, &delta_phi);
    solve_lambda -= delta_lambda;
    solve_phi -= delta_phi;
    if (!wintri_snap_solver_box(&solve_lambda, &solve_phi, p) ||
        !wintri_fast_evaluate(solve_lambda, solve_phi, p, &current)) {
      return RowResult::kNumericalFailure;
    }
  }
  return RowResult::kNumericalFailure;
}

template <bool Lat1Zero>
__global__ __launch_bounds__(32, 1) void wintri_inverse_small_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;

  constexpr double radius = 6371007.180918474;
  constexpr double cos_lat1 =
      Lat1Zero ? 1.0 : 0x1.45f306dc9c884p-1;
  constexpr double lat1 =
      Lat1Zero ? 0.0 : 0x1.c2e9b31023ac9p-1;
  constexpr double inverse_x_limit =
      Lat1Zero ? 0x1.3168055b04c34p+24 : 0x1.f3d583b7a61e0p+23;
  constexpr double inverse_y_limit = 0x1.3168055b04c55p+23;
  const WintriParameters parameters{
      radius,
      1.0 / radius,
      lat1,
      cos_lat1,
      0.0,
      0.0,
      0.0,
      -180.0,
      180.0,
      -90.0,
      90.0,
      -inverse_x_limit,
      inverse_x_limit,
      -inverse_y_limit,
      inverse_y_limit,
      1.25e-7,
      2.5e-7,
      0x1.6171e317677b9p-46,
      0x1.6171e317677b9p-45,
      0.5 * kPi * (1.0 + cos_lat1),
      1.0e-14,
      1.0e-4,
      0.0,
  };
  const double first = x[row];
  const double second = y[row];
  double longitude = NAN;
  double latitude = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    RowResult result = wintri_inverse_fast_row(first, second, parameters,
                                               &longitude, &latitude);
    if (result == RowResult::kNumericalFailure) {
      result = wintri_inverse_row<true, true>(first, second, parameters,
                                              &longitude, &latitude);
    }
    status = static_cast<uint8_t>(result);
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    longitude = NAN;
    latitude = NAN;
  }
  out_x[row] = longitude;
  out_y[row] = latitude;
  status_out[row] = status;
}

}  // namespace
