// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Oblique Stereographic row functions and exact-profile small-batch inverse
// kernels. repair.cu includes this header after its parameter structures,
// row results, and domain helpers, which it uses.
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

__device__ __forceinline__ double sterea_isometric_latitude(double phi,
                                                             double e) {
  double sin_phi, cos_phi;
  sincos(phi, &sin_phi, &cos_phi);
  return asinh(sin_phi / cos_phi) - e * atanh(e * sin_phi);
}

// The principal-angle, denominator and projected-radius guards of the
// oblique stereographic rows are cugeo-proj's own, not established as PROJ's
// rejections, so a row they fail is OUTSIDE_IMPLEMENTATION_LIMITS.
__device__ __forceinline__ RowResult sterea_forward_radians(
    double delta_lon, double phi, const StereaParameters& p, double* dx,
    double* dy) {
  double Lambda = p.C * delta_lon;
  if (!principal_angle(&Lambda)) return RowResult::kOutsideLimits;

  double sin_chi;
  double cos_chi;
  if (phi == kHalfPi) {
    sin_chi = 1.0;
    cos_chi = 0.0;
  } else if (phi == -kHalfPi) {
    sin_chi = -1.0;
    cos_chi = 0.0;
  } else {
    const double q = p.log_K + p.C * sterea_isometric_latitude(phi, p.e);
    if (!isfinite(q)) return RowResult::kNumericalFailure;
    // These are sin(asin(tanh(q))) and cos(asin(tanh(q))) directly.  The
    // reciprocal cosh form retains the log-domain overflow protection while
    // avoiding an inverse trig followed immediately by a trig pair.
    sin_chi = tanh(q);
    cos_chi = 1.0 / cosh(q);
  }

  double sin_Lambda, cos_Lambda;
  sincos(Lambda, &sin_Lambda, &cos_Lambda);
  const double denominator =
      1.0 + p.sin_chi0 * sin_chi +
      p.cos_chi0 * cos_chi * cos_Lambda;
  if (!(denominator > 0.0) || !isfinite(denominator)) {
    return RowResult::kOutsideLimits;
  }

  const double scale = p.a * p.k0 * p.two_R / denominator;
  const double local_x = scale * cos_chi * sin_Lambda;
  const double local_y =
      scale * (p.cos_chi0 * sin_chi -
               p.sin_chi0 * cos_chi * cos_Lambda);
  if (!isfinite(local_x) || !isfinite(local_y)) {
    return RowResult::kNumericalFailure;
  }
  if (hypot(local_x, local_y) > p.maximum_projected_radius) {
    return RowResult::kOutsideLimits;
  }
  *dx = local_x;
  *dy = local_y;
  return RowResult::kOk;
}

__device__ __forceinline__ RowResult sterea_forward_row(
    double lon, double lat, const StereaParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p)) return static_cast<RowResult>(
        cugeo_proj_geographic_bound_status(lon, lat));
  const double delta_lon = normalized_delta_longitude(lon, p.lam0);
  const double phi = lat * kDegreesToRadians;
  double dx;
  double dy;
  const RowResult result =
      sterea_forward_radians(delta_lon, phi, p, &dx, &dy);
  if (result != RowResult::kOk) return result;
  const double x = p.x0 + dx;
  const double y = p.y0 + dy;
  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

__device__ __forceinline__ bool sterea_inverse_conformal_latitude(
    double sin_chi, const StereaParameters& p, double* phi_out) {
  if (sin_chi == 1.0 || sin_chi == -1.0) {
    *phi_out = copysign(kHalfPi, sin_chi);
    return true;
  }
  const double target =
      (atanh(sin_chi) - p.log_K) * p.inverse_C;
  if (!isfinite(target)) return false;

  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();

  double lower = -kPoleInterior;
  double upper = kPoleInterior;
  const double initial_sine = tanh(target);
  const double initial_cosine = 1.0 / cosh(target);
  const double initial_e_sine = p.e * initial_sine;
  const double initial_residual = -p.e * atanh(initial_e_sine);
  const double inverse_initial_derivative =
      initial_cosine * (1.0 - initial_e_sine * initial_e_sine) /
      (1.0 - p.e * p.e);
  // Apply the first Newton correction from quantities already available in
  // the spherical inverse. This removes a full sincos/asinh iteration from
  // the common ellipsoidal path.
  double phi =
      asin(initial_sine) - initial_residual * inverse_initial_derivative;
  phi = fmin(upper, fmax(lower, phi));
  #pragma unroll 1
  for (int iteration = 0; iteration < 8; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(kTelemetryStereaConformalInverse,
                                           iteration);
    double sin_phi, cos_phi;
    sincos(phi, &sin_phi, &cos_phi);
    const double e_sin_phi = p.e * sin_phi;
    const double residual =
        asinh(sin_phi / cos_phi) - p.e * atanh(e_sin_phi) - target;
    const double inverse_derivative =
        cos_phi * (1.0 - e_sin_phi * e_sin_phi) /
        (1.0 - p.e * p.e);
    if (!isfinite(residual) || !isfinite(inverse_derivative) ||
        !(inverse_derivative > 0.0)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryStereaConformalInverse, false, false);
    }
    const double correction = residual * inverse_derivative;
    const double correction_metres = fabs(correction) * p.a;
    if (isfinite(correction_metres) &&
        correction_metres <= p.geographic_correction_budget) {
      *phi_out = phi;
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryStereaConformalInverse, true, false);
    }
    if (residual > 0.0)
      upper = phi;
    else
      lower = phi;
    double candidate = phi - correction;
    if (!isfinite(candidate) || !(candidate > lower && candidate < upper)) {
      candidate = lower + 0.5 * (upper - lower);
    }
    phi = candidate;
  }

  double sin_phi, cos_phi;
  sincos(phi, &sin_phi, &cos_phi);
  const double e_sin_phi = p.e * sin_phi;
  const double residual =
      asinh(sin_phi / cos_phi) - p.e * atanh(e_sin_phi) - target;
  const double inverse_derivative =
      cos_phi * (1.0 - e_sin_phi * e_sin_phi) /
      (1.0 - p.e * p.e);
  const double correction_metres = fabs(residual * inverse_derivative) * p.a;
  if (!isfinite(correction_metres) ||
      correction_metres > p.geographic_correction_budget) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryStereaConformalInverse,
                                        false, false);
  }
  *phi_out = phi;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryStereaConformalInverse, true,
                                      false);
}

template <bool ExactProfile = false>
__device__ __forceinline__ RowResult sterea_inverse_row(
    double x, double y, const StereaParameters& p, double* out_lon,
    double* out_lat, double exact_inverse_divisor = 0.0) {
  if (!projected_domain(x, y, p)) return RowResult::kOutsideLimits;
  const double dx = x - p.x0;
  const double dy = y - p.y0;
  if (!isfinite(dx) || !isfinite(dy)) return RowResult::kNumericalFailure;
  const double projected_radius_squared = fma(dx, dx, dy * dy);
  const double maximum_radius_squared =
      p.maximum_projected_radius * p.maximum_projected_radius;
  if (!isfinite(projected_radius_squared) ||
      projected_radius_squared > maximum_radius_squared) {
    return RowResult::kOutsideLimits;
  }

  const double divisor = p.a * p.k0;
  const double u =
      ExactProfile ? dx * exact_inverse_divisor : dx / divisor;
  const double v =
      ExactProfile ? dy * exact_inverse_divisor : dy / divisor;
  double sin_chi;
  double Lambda;
  if (u == 0.0 && v == 0.0) {
    sin_chi = p.sin_chi0;
    Lambda = copysign(0.0, u);
  } else {
    // Substitute sin(2 atan(rho/(2R))) and cos(2 atan(rho/(2R)))
    // into the inverse sphere equations.  The common factors cancel, avoiding
    // a square root, an atan and a trig pair on the ordinary finite range.
    const double inverse_R = 2.0 / p.two_R;
    const double scaled_u = u * inverse_R;
    const double scaled_v = v * inverse_R;
    const double radial_quarter =
        0.25 * fma(scaled_u, scaled_u, scaled_v * scaled_v);
    const double sphere_denominator = 1.0 + radial_quarter;
    double asin_argument =
        ((1.0 - radial_quarter) * p.sin_chi0 +
         scaled_v * p.cos_chi0) /
        sphere_denominator;
    if (asin_argument < -1.0 || asin_argument > 1.0) {
      const double excess = fabs(asin_argument) - 1.0;
      if (excess > 8.0 * DBL_EPSILON) {
        return RowResult::kNumericalFailure;
      }
      asin_argument = copysign(1.0, asin_argument);
    }
    sin_chi = asin_argument;
    Lambda =
        atan2(scaled_u, (1.0 - radial_quarter) * p.cos_chi0 -
                            scaled_v * p.sin_chi0);
  }
  if (!principal_angle(&Lambda)) return RowResult::kOutsideLimits;
  const double delta_lon = Lambda * p.inverse_C;
  double phi;
  if (!sterea_inverse_conformal_latitude(sin_chi, p, &phi)) {
    return RowResult::kNumericalFailure;
  }

  double check_x;
  double check_y;
  const RowResult check =
      sterea_forward_radians(delta_lon, phi, p, &check_x, &check_y);
  if (check != RowResult::kOk) return check;
  const double residual_x = check_x - dx;
  const double residual_y = check_y - dy;
  const double residual_squared =
      fma(residual_x, residual_x, residual_y * residual_y);
  const double budget_squared =
      p.projected_residual_budget * p.projected_residual_budget;
  if (!isfinite(residual_squared) || residual_squared > budget_squared) {
    return RowResult::kNumericalFailure;
  }

  const double lon = snap_boundary(represented_longitude(delta_lon, p),
                                   p.forward_lon_min, p.forward_lon_max);
  const double lat = snap_boundary(phi * kRadiansToDegrees,
                                   p.forward_lat_min, p.forward_lat_max);
  if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

template <int Profile>
__global__ __launch_bounds__(32, 1) void
sterea_inverse_exact_small_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;

  // Both registered profiles are immutable. Embedding their prepared values
  // removes the generic descriptor and 200-byte parameter payload from the
  // measured one-warp launch while leaving every other layout on the generic
  // kernel. The ABI has already rejected partial overlap, so reading both
  // ordinates before either store preserves exact in-place execution.
  constexpr StereaParameters parameters = exact_sterea_parameters<Profile>();
  const double first = x[row];
  const double second = y[row];
  double longitude = NAN;
  double latitude = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    constexpr double inverse_divisor =
        Profile == 0 ? 0x1.50b9bb2e30c43p-23 : 0x1.50c3bb4236169p-23;
    status = static_cast<uint8_t>(sterea_inverse_row<true>(
        first, second, parameters, &longitude, &latitude, inverse_divisor));
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    longitude = NAN;
    latitude = NAN;
  }
  out_x[row] = longitude;
  out_y[row] = latitude;
  status_out[row] = status;
}

template <int Profile>
__global__ __launch_bounds__(32, 1) void sterea_inverse_exact_small_descriptor_kernel(
    cugeo_proj_device_io io) {
  const size_t row = threadIdx.x;
  if (row >= io.x.count) return;
  constexpr StereaParameters parameters = exact_sterea_parameters<Profile>();
  const double first = cugeo_proj_load64(io.x, row);
  const double second = cugeo_proj_load64(io.y, row);
  double longitude = NAN;
  double latitude = NAN;
  uint8_t status;
  if (!cugeo_proj_valid_at(io.has_input_validity ? &io.input_validity : nullptr,
                        row)) {
    status = CUGEO_PROJ_ROW_NULL_INPUT;
  } else if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    constexpr double inverse_divisor =
        Profile == 0 ? 0x1.50b9bb2e30c43p-23 : 0x1.50c3bb4236169p-23;
    status = static_cast<uint8_t>(sterea_inverse_row<true>(
        first, second, parameters, &longitude, &latitude, inverse_divisor));
  }
  if (status != CUGEO_PROJ_ROW_OK) longitude = latitude = NAN;
  cugeo_proj_store64(io.out_x, row, longitude);
  cugeo_proj_store64(io.out_y, row, latitude);
  cugeo_proj_status_at(io.status, row, status);
}

}  // namespace
