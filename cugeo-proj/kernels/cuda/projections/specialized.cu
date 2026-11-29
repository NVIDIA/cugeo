// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2001, Thomas Flemming, tf@ttqv.com
// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT

// Native fp64 Hotine Oblique Mercator, Krovak, and Geostationary kernels.
//
// The Krovak setup constants and the order-6 conformal-to-geodetic series follow
// PROJ's krovak.cpp and tmerc.cpp.
// Modified for cugeo-proj's prepared parameters, strict domains, bounded inverse
// residuals, strided buffers, validity, row-status, in-place, and caller-stream
// contracts. See THIRD_PARTY_NOTICES.md.

#include "../common/runtime.cuh"
#include "../common/qualification_telemetry.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr uint32_t kOmercMethod = CUGEO_PROJ_CUDA_OBLIQUE_MERCATOR;
constexpr uint32_t kKrovakMethod = CUGEO_PROJ_CUDA_KROVAK;
constexpr uint32_t kGeosMethod = CUGEO_PROJ_CUDA_GEOSTATIONARY;
constexpr unsigned kThreads = 256;
#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
constexpr uint32_t kTelemetryOmercGeodetic = 11;
#endif
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHalfPi = 0.5 * kPi;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;

// Method 20, Hotine Oblique Mercator, argument-layout version 2:
//   0 a, 1 e, 2 B, 3 A_norm, 4 H,
//   5 sin(gamma_0), 6 cos(gamma_0),
//   7 sin(gamma_c), 8 cos(gamma_c),
//   9 u_offset, 10 adjusted lambda_0, 11 x_0, 12 y_0,
//  13 variant (0 = EPSG 9812/A, 1 = EPSG 9815/B),
//  14 EPSG 8813 Azimuth of initial line, radians,
//  15 EPSG 8814 Angle from Rectified to Skew Grid, radians,
//  16..19 forward lon/lat bounds in degrees,
//  20..23 inverse x/y bounds in metres.
//
// Slot 14 deliberately names EPSG parameter 8813 exactly. Setup must look up
// "Azimuth of initial line" and use it to lower gamma_0 and lambda_0. The
// similarly worded "Azimuth at projection centre" is not the EPSG parameter;
// confusing them silently lowers ordinary CRSes with zero azimuth. The row
// kernel consumes the already corrected lowered values.
// Variant A has a false-origin coordinate and therefore u_offset == 0. Variant
// B has coordinates at projection centre and therefore subtracts the lowered
// centre ordinate u_c through u_offset.
struct OmercParameters {
  double a, e, B, A_norm, H;
  double sin_gamma0, cos_gamma0, sin_gamma_c, cos_gamma_c;
  double u_offset, lam0, x0, y0;
  double variant, alpha_8813, gamma_8814;
  double forward_lon_min, forward_lon_max;
  double forward_lat_min, forward_lat_max;
  double inverse_x_min, inverse_x_max;
  double inverse_y_min, inverse_y_max;
  // Host-derived once from immutable setup; avoids one uniform device log per
  // inverse row without changing the public plan argument layout.
  double log_H;
};

// Method 21, Krovak, argument-layout version 2:
//   0 a, 1 e, 2 B, 3 k, 4 n, 5 r_0_norm, 6 tan_half_p,
//   7 sin(alpha_c), 8 cos(alpha_c), 9 lambda_0,
//  10 x_offset, 11 y_offset,
//  12 orientation (0 = EPSG 9819 regular, 1 = EPSG 1041 north),
//  13 easting-axis sign, 14 northing-axis sign,
//  15 offset convention (must be -1, subtractive),
//  16..19 forward lon/lat bounds in degrees,
//  20..23 inverse x/y bounds in metres.
//
// This artifact applies the selected method's axis order and signs directly:
// regular Krovak has southing/westing results, north-oriented Krovak has
// easting/northing results, and both store x_offset=-false_easting,
// y_offset=-false_northing. Modified Krovak methods 1042/1043 are intentionally
// not representable here.
struct KrovakParameters {
  double a, e, B, k, n, r0_norm, tan_half_p;
  double sin_alpha_c, cos_alpha_c, lam0, x_offset, y_offset;
  double orientation, easting_axis_sign, northing_axis_sign;
  double offset_convention;
  double forward_lon_min, forward_lon_max;
  double forward_lat_min, forward_lat_max;
  double inverse_x_min, inverse_x_max;
  double inverse_y_min, inverse_y_max;
  // Host-derived immutable logarithms remove three uniform transcendental
  // evaluations from each inverse row while preserving the equation order.
  double log_tan_half_p, log_r0_norm, log_k;
};

// Inverse-only payloads for the measured one-warp, all-valid contiguous path.
// Setup-only fields remain in the generic parameter objects and are validated
// before dispatch. These compact values contain exactly the members consumed
// by the unchanged inverse row functions.
struct OmercInverseParameters {
  double a, e, B, A_norm;
  double sin_gamma0, cos_gamma0, sin_gamma_c, cos_gamma_c;
  double u_offset, lam0, x0, y0;
  double forward_lon_min, forward_lon_max;
  double forward_lat_min, forward_lat_max;
  double inverse_x_min, inverse_x_max;
  double inverse_y_min, inverse_y_max;
  double log_H;
};

template <bool RegularOrientation>
struct ExactKrovakInverseParameters {
  // Both registered Krovak profiles share one immutable historical-Bessel
  // setup. Keeping those exact values in the specialized kernel removes the
  // 168-byte launch payload that otherwise dominates one-warp batches.
  static constexpr double a = 6377397.155;
  static constexpr double e = 0.08169683121525584;
  static constexpr double B = 1.0005974983715413;
  static constexpr double n = 0.9799247046208299;
  static constexpr double r0_norm = 0.20353742648832954;
  static constexpr double sin_alpha_c = 0.5043488898136458;
  static constexpr double cos_alpha_c = 0.8634999695099839;
  static constexpr double lam0 = 0.43342343091192514;
  static constexpr double x_offset = -0.0;
  static constexpr double y_offset = -0.0;
  static constexpr double forward_lon_min = 12.09;
  static constexpr double forward_lon_max = 22.56;
  static constexpr double forward_lat_min = 47.73;
  static constexpr double forward_lat_max = 51.06;
  static constexpr double inverse_x_min =
      RegularOrientation ? 850000.0 : -1000000.0;
  static constexpr double inverse_x_max =
      RegularOrientation ? 1400000.0 : -100000.0;
  static constexpr double inverse_y_min =
      RegularOrientation ? 100000.0 : -1400000.0;
  static constexpr double inverse_y_max =
      RegularOrientation ? 1000000.0 : -850000.0;
  static constexpr double log_tan_half_p = 2.2956620607449088;
  static constexpr double log_r0_norm = -1.5919053770620188;
  static constexpr double log_k = 0.003413331915500448;
};

// Method 22, PROJ Geostationary Satellite extension, layout version 2:
//   0 a, 1 h, 2 H=h+a, 3 equatorial radius squared,
//   4 polar radius squared, 5 lambda_0, 6 x_0, 7 y_0,
//   8 sweep (0 = X, 1 = Y),
//   9 minimum unit-vector inverse discriminant (strictly positive),
//  10..13 forward lon/lat bounds in degrees,
//  14..17 inverse x/y bounds in metres.
// Sweep X and Y are explicit immutable plan choices. There is no invented EPSG
// method code for either PROJ extension.
struct GeosParameters {
  double a, h, H, r_eq2, r_pol2, lam0, x0, y0;
  double sweep, minimum_discriminant;
  double forward_lon_min, forward_lon_max;
  double forward_lat_min, forward_lat_max;
  double inverse_x_min, inverse_x_max;
  double inverse_y_min, inverse_y_max;
  // Host-derived uniforms avoid repeating invariant fp64 divisions and the
  // normalized quadratic constant in every inverse lane.
  double ellipsoid_ratio, normalized_c;
};

enum class RowResult : uint8_t {
  kOk = CUGEO_PROJ_ROW_OK,
  kOutOfDomain = CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
  kOutsideLimits = CUGEO_PROJ_ROW_OUTSIDE_LIMITS,
  kNumericalFailure = CUGEO_PROJ_ROW_NUMERICAL_FAILURE,
};

__host__ inline bool host_finite(double value) { return std::isfinite(value); }

__host__ inline bool ordered_finite(double lower, double upper) {
  return host_finite(lower) && host_finite(upper) && lower <= upper;
}

__host__ inline bool unit_pair(double sine, double cosine) {
  if (!host_finite(sine) || !host_finite(cosine)) return false;
  return std::abs(std::hypot(sine, cosine) - 1.0) <= 32.0 * DBL_EPSILON;
}

template <typename Parameters>
__host__ bool valid_bounds(const Parameters& p) {
  return ordered_finite(p.forward_lon_min, p.forward_lon_max) &&
         ordered_finite(p.forward_lat_min, p.forward_lat_max) &&
         ordered_finite(p.inverse_x_min, p.inverse_x_max) &&
         ordered_finite(p.inverse_y_min, p.inverse_y_max);
}

__host__ bool valid_parameters(const OmercParameters& p) {
  if (!host_finite(p.a) || p.a <= 0.0 || !host_finite(p.e) || p.e < 0.0 ||
      p.e >= 1.0 || !host_finite(p.B) || p.B <= 0.0 ||
      !host_finite(p.A_norm) || p.A_norm <= 0.0 || !host_finite(p.H) ||
      p.H <= 0.0 || !unit_pair(p.sin_gamma0, p.cos_gamma0) ||
      !unit_pair(p.sin_gamma_c, p.cos_gamma_c) ||
      !host_finite(p.u_offset) || !host_finite(p.lam0) ||
      !host_finite(p.x0) || !host_finite(p.y0) ||
      !host_finite(p.alpha_8813) || !host_finite(p.gamma_8814) ||
      !valid_bounds(p)) {
    return false;
  }
  if (p.variant != 0.0 && p.variant != 1.0) return false;
  if (p.variant == 0.0 && p.u_offset != 0.0) return false;
  return std::abs(std::sin(p.gamma_8814) - p.sin_gamma_c) <=
             32.0 * DBL_EPSILON &&
         std::abs(std::cos(p.gamma_8814) - p.cos_gamma_c) <=
             32.0 * DBL_EPSILON;
}

__host__ bool valid_parameters(const KrovakParameters& p) {
  if (!host_finite(p.a) || !host_finite(p.e) || !host_finite(p.B) ||
      !host_finite(p.k) || !host_finite(p.n) || !host_finite(p.r0_norm) ||
      !host_finite(p.tan_half_p) || !unit_pair(p.sin_alpha_c, p.cos_alpha_c) ||
      !host_finite(p.lam0) || !host_finite(p.x_offset) ||
      !host_finite(p.y_offset) || p.offset_convention != -1.0 ||
      !valid_bounds(p)) {
    return false;
  }
  if (p.orientation != 0.0 && p.orientation != 1.0) return false;
  const double expected_sign = p.orientation == 0.0 ? -1.0 : 1.0;
  if (p.easting_axis_sign != expected_sign ||
      p.northing_axis_sign != expected_sign) {
    return false;
  }
  // The public surface contains only the two exact registered profiles. This
  // bit-exact gate also proves that the small-batch specialization below may
  // compile their immutable setup and domains into the kernel.
  const bool regular = p.orientation == 0.0;
  return p.a == 6377397.155 && p.e == 0.08169683121525584 &&
         p.B == 1.0005974983715413 && p.k == 1.0034191639665706 &&
         p.n == 0.9799247046208299 &&
         p.r0_norm == 0.20353742648832954 &&
         p.tan_half_p == 9.93100876732591 &&
         p.sin_alpha_c == 0.5043488898136458 &&
         p.cos_alpha_c == 0.8634999695099839 &&
         p.lam0 == 0.43342343091192514 && p.x_offset == 0.0 &&
         p.y_offset == 0.0 && p.forward_lon_min == 12.09 &&
         p.forward_lon_max == 22.56 && p.forward_lat_min == 47.73 &&
         p.forward_lat_max == 51.06 &&
         p.inverse_x_min == (regular ? 850000.0 : -1000000.0) &&
         p.inverse_x_max == (regular ? 1400000.0 : -100000.0) &&
         p.inverse_y_min == (regular ? 100000.0 : -1400000.0) &&
         p.inverse_y_max == (regular ? 1000000.0 : -850000.0);
}

__host__ bool valid_parameters(const GeosParameters& p) {
  if (!host_finite(p.a) || !host_finite(p.h) || !host_finite(p.H) ||
      !host_finite(p.r_eq2) || !host_finite(p.r_pol2) ||
      !host_finite(p.lam0) || !host_finite(p.x0) || !host_finite(p.y0) ||
      p.a <= 0.0 || p.h <= 0.0 || p.H <= p.h || p.H != p.h + p.a ||
      p.r_eq2 <= 0.0 || p.r_pol2 <= 0.0 || p.r_pol2 > p.r_eq2 ||
      p.h / p.a > 1.0e10 || (p.sweep != 0.0 && p.sweep != 1.0) ||
      !host_finite(p.minimum_discriminant) ||
      !(p.minimum_discriminant > 0.0 && p.minimum_discriminant < 1.0) ||
      !valid_bounds(p)) {
    return false;
  }
  const double radius_tolerance = 16.0 * DBL_EPSILON * p.r_eq2;
  return std::abs(p.r_eq2 - p.a * p.a) <= radius_tolerance;
}

template <typename Parameters>
__device__ __forceinline__ bool geographic_domain(double lon, double lat,
                                                   const Parameters& p) {
  return lon >= p.forward_lon_min && lon <= p.forward_lon_max &&
         lat >= p.forward_lat_min && lat <= p.forward_lat_max;
}

template <typename Parameters>
__device__ __forceinline__ bool projected_domain(double x, double y,
                                                  const Parameters& p) {
  return x >= p.inverse_x_min && x <= p.inverse_x_max &&
         y >= p.inverse_y_min && y <= p.inverse_y_max;
}

__device__ __forceinline__ double normalized_delta_longitude(double lon,
                                                              double lam0) {
  double delta = lon * kDegreesToRadians - lam0;
  if (delta > kPi || delta < -kPi) {
    delta = fmod(delta + kPi, kTwoPi);
    if (delta < 0.0) delta += kTwoPi;
    delta -= kPi;
  }
  return delta;
}

template <typename Parameters>
__device__ __forceinline__ double represented_longitude(double lam,
                                                         const Parameters& p) {
  const double unwrapped = lam + p.lam0;
  double wrapped = unwrapped - kTwoPi * rint(unwrapped / kTwoPi);
  double lon = wrapped * kRadiansToDegrees;
  if (fabs(fabs(unwrapped) - kPi) <= 4.0 * DBL_EPSILON)
    lon = copysign(180.0, unwrapped);
  const double midpoint =
      p.forward_lon_min + 0.5 * (p.forward_lon_max - p.forward_lon_min);
  // Canonical and deliberately broad domains already contain this principal
  // representation. Avoid a second reduction in the common case.
  if (lon < p.forward_lon_min || lon > p.forward_lon_max)
    lon += 360.0 * rint((midpoint - lon) / 360.0);
  return lon;
}

__device__ __forceinline__ double snap_boundary(double value, double lower,
                                                 double upper) {
  if (value >= lower && value <= upper) return value;
  const double scale = fmax(1.0, fmax(fabs(lower), fabs(upper)));
  const double tolerance = 64.0 * DBL_EPSILON * scale;
  if (value < lower && lower - value <= tolerance) return lower;
  if (value > upper && value - upper <= tolerance) return upper;
  return value;
}

__device__ __forceinline__ double inverse_log_tangent(double log_t) {
  if (log_t >= 0.0)
    return -kHalfPi + 2.0 * atan(exp(-log_t));
  return kHalfPi - 2.0 * atan(exp(log_t));
}

__device__ __forceinline__ bool checked_asin(double argument,
                                              double* result) {
  constexpr double kRoundoff = 16.0 * DBL_EPSILON;
  if (!isfinite(argument) || fabs(argument) > 1.0 + kRoundoff) return false;
  *result = asin(fmin(1.0, fmax(-1.0, argument)));
  return isfinite(*result);
}

__device__ __forceinline__ void hyperbolic_ratios(double value,
                                                   double* tanh_value,
                                                   double* sech_value) {
  const double z = exp(-fabs(value));
  const double denominator = fma(z, z, 1.0);
  *tanh_value = copysign((1.0 - z * z) / denominator, value);
  *sech_value = (2.0 * z) / denominator;
}

template <bool ExactProfile = false>
__device__ __forceinline__ bool omerc_geodetic_from_log_t(
    double log_t, double e, double* phi_out) {
  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  // For the two exact WGS84 profiles, the fixed-point map contracts by at
  // most e^2 / (1 - e^2). With the profile latitude bounds and scaled stopping
  // gate below, the remaining surface error is less than 0.65 micrometres.
  // Keep the original near-machine-epsilon gate for the generic fallback.
  constexpr double kStepTolerance =
      ExactProfile ? 8.0e-12 : 2.0 * DBL_EPSILON;
  double phi = inverse_log_tangent(log_t);
  double delta = INFINITY;
  for (int iteration = 0; iteration < 15; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(kTelemetryOmercGeodetic,
                                           iteration);
    const double e_sin = e * sin(phi);
    if (fabs(e_sin) >= 1.0) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryOmercGeodetic, false,
                                          false);
    }
    const double correction =
        0.5 * e * (log1p(-e_sin) - log1p(e_sin));
    const double next = inverse_log_tangent(log_t + correction);
    delta = next - phi;
    phi = next;
    if (fabs(delta) <= kStepTolerance * (1.0 + fabs(phi))) break;
  }
  *phi_out = phi;
  // The final fixed-point delta is the inverse equation's angular residual.
  // Its bound is substantially tighter than one micrometre at Earth scale.
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryOmercGeodetic,
      isfinite(phi) && isfinite(delta) &&
          fabs(delta) <= 2.0 * kStepTolerance * (1.0 + fabs(phi)),
      false);
}

__device__ __forceinline__ double krovak_exact_conformal_to_geodetic(
    double angle) {
  // Poder/Engsager order-6 conformal-to-geodetic series, specialized to the
  // historical Bessel ellipsoid fixed by EPSG:5513 and EPSG:5514.
  // Rebuilt from PROJ's historical eccentricity rather than modern Bessel
  // flattening. The latter shifts hard boundary rows by several micrometres.
  constexpr double p0 = 0.0033464916402652515;
  constexpr double p1 = 6.5325401243050276e-06;
  constexpr double p2 = 1.7488220261696194e-08;
  constexpr double p3 = 5.323455395222361e-11;
  constexpr double p4 = 1.737731798014112e-13;
  constexpr double p5 = 5.947923097986818e-16;
  double sin_two, cos_two;
  sincos(2.0 * angle, &sin_two, &cos_two);
  const double two_cos = 2.0 * cos_two;
  double h2 = 0.0;
  double h1 = p5;
  double h = fma(two_cos, h1, p4 - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, p3 - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, p2 - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, p1 - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, p0 - h2);
  return fma(h, sin_two, angle);
}

// The oblique Mercator and Krovak rows guard their arithmetic past the
// registered bounds (a pole, a tangent or arcsine argument at its limit) with
// checks of cugeo-proj's own, which are not established as PROJ's rejections,
// so a row they fail is OUTSIDE_IMPLEMENTATION_LIMITS.
__device__ __forceinline__ RowResult omerc_forward(
    double lon, double lat, const OmercParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p)) return static_cast<RowResult>(
        cugeo_proj_geographic_bound_status(lon, lat));
  const double phi = lat * kDegreesToRadians;
  if (!(phi > -kHalfPi && phi < kHalfPi)) return RowResult::kOutsideLimits;
  const double lam = normalized_delta_longitude(lon, p.lam0);
  const double e_sin = p.e * sin(phi);
  const double tangent = tan(0.25 * kPi - 0.5 * phi);
  if (!(tangent > 0.0) || fabs(e_sin) >= 1.0)
    return RowResult::kOutsideLimits;
  const double log_t = log(tangent) +
                       0.5 * p.e *
                           (log1p(e_sin) - log1p(-e_sin));
  const double log_q = log(p.H) - p.B * log_t;
  double s_over_t, one_over_t;
  hyperbolic_ratios(log_q, &s_over_t, &one_over_t);
  double sin_b_lam, cos_b_lam;
  sincos(p.B * lam, &sin_b_lam, &cos_b_lam);
  const double U = fma(-sin_b_lam * p.cos_gamma0, one_over_t,
                       s_over_t * p.sin_gamma0);
  if (!(U > -1.0 && U < 1.0)) return RowResult::kOutsideLimits;
  const double v = -(p.A_norm / p.B) * atanh(U);
  const double numerator = fma(s_over_t, p.cos_gamma0,
                               sin_b_lam * one_over_t * p.sin_gamma0);
  const double u = (p.A_norm / p.B) *
                       atan2(numerator, cos_b_lam * one_over_t) -
                   p.u_offset;
  const double x = fma(p.a, fma(v, p.cos_gamma_c, u * p.sin_gamma_c), p.x0);
  const double y = fma(p.a, fma(u, p.cos_gamma_c, -v * p.sin_gamma_c), p.y0);
  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

template <bool ExactProfile = false, typename Parameters>
__device__ __forceinline__ RowResult omerc_inverse(
    double x, double y, const Parameters& p, double* out_lon,
    double* out_lat) {
  if (!projected_domain(x, y, p)) return RowResult::kOutsideLimits;
  const double cx = (x - p.x0) / p.a;
  const double cy = (y - p.y0) / p.a;
  const double v = fma(cx, p.cos_gamma_c, -cy * p.sin_gamma_c);
  const double u = fma(cx, p.sin_gamma_c, cy * p.cos_gamma_c) + p.u_offset;
  const double log_q = -p.B * v / p.A_norm;
  double s_over_t, one_over_t;
  hyperbolic_ratios(log_q, &s_over_t, &one_over_t);
  double sin_b_u, cos_b_u;
  sincos(p.B * u / p.A_norm, &sin_b_u, &cos_b_u);
  const double U = fma(sin_b_u * p.cos_gamma0, one_over_t,
                       s_over_t * p.sin_gamma0);
  if (!(U > -1.0 && U < 1.0)) return RowResult::kOutsideLimits;
  const double log_t =
      (p.log_H - 0.5 * (log1p(U) - log1p(-U))) / p.B;
  double phi;
  if (!omerc_geodetic_from_log_t<ExactProfile>(log_t, p.e, &phi))
    return RowResult::kNumericalFailure;
  const double numerator = fma(s_over_t, p.cos_gamma0,
                               -sin_b_u * one_over_t * p.sin_gamma0);
  const double lam = -atan2(numerator, cos_b_u * one_over_t) / p.B;
  const double lon = snap_boundary(represented_longitude(lam, p),
                                   p.forward_lon_min, p.forward_lon_max);
  const double lat = snap_boundary(phi * kRadiansToDegrees,
                                   p.forward_lat_min, p.forward_lat_max);
  if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
  if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

template <bool RegularOrientation>
__device__ __forceinline__ RowResult krovak_forward(
    double lon, double lat, const KrovakParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p)) return static_cast<RowResult>(
        cugeo_proj_geographic_bound_status(lon, lat));
  const double phi = lat * kDegreesToRadians;
  if (!(phi > -kHalfPi && phi < kHalfPi)) return RowResult::kOutsideLimits;
  const double lam = normalized_delta_longitude(lon, p.lam0);
  const double e_sin = p.e * sin(phi);
  const double tangent = tan(0.25 * kPi + 0.5 * phi);
  if (!(tangent > 0.0) || fabs(e_sin) >= 1.0)
    return RowResult::kOutsideLimits;
  const double log_q = log(p.k) + p.B * log(tangent) -
                       0.5 * p.B * p.e *
                           (log1p(e_sin) - log1p(-e_sin));
  const double U = -inverse_log_tangent(log_q);
  const double V = -p.B * lam;
  double sin_u, cos_u, sin_v, cos_v;
  sincos(U, &sin_u, &cos_u);
  sincos(V, &sin_v, &cos_v);
  double T;
  if (!checked_asin(fma(p.cos_alpha_c, sin_u,
                         p.sin_alpha_c * cos_u * cos_v),
                    &T))
    return RowResult::kOutsideLimits;
  const double cos_t = cos(T);
  if (!(cos_t > 0.0)) return RowResult::kOutsideLimits;
  double D;
  if (!checked_asin(cos_u * sin_v / cos_t, &D))
    return RowResult::kOutsideLimits;
  const double cone_tangent = tan(0.25 * kPi + 0.5 * T);
  if (!(cone_tangent > 0.0)) return RowResult::kOutsideLimits;
  const double r_norm =
      p.r0_norm * exp(p.n * (log(p.tan_half_p) - log(cone_tangent)));
  double sin_theta, cos_theta;
  sincos(p.n * D, &sin_theta, &cos_theta);
  const double easting = fma(-p.a * r_norm, sin_theta, p.x_offset);
  const double northing = fma(-p.a * r_norm, cos_theta, p.y_offset);
  if (!isfinite(easting) || !isfinite(northing)) {
    return RowResult::kNumericalFailure;
  }
  if constexpr (RegularOrientation) {
    // EPSG:9819 exposes southing, westing. Its always_xy first/second result is
    // therefore the sign-reversed northing/easting pair. EPSG:1041 retains the
    // ordinary easting, northing order below.
    *out_x = -northing;
    *out_y = -easting;
  } else {
    *out_x = easting;
    *out_y = northing;
  }
  return RowResult::kOk;
}

template <bool RegularOrientation, typename Parameters>
__device__ __forceinline__ RowResult krovak_inverse(
    double x, double y, const Parameters& p, double* out_lon,
    double* out_lat) {
  if (!projected_domain(x, y, p)) return RowResult::kOutsideLimits;
  double easting;
  double northing;
  if constexpr (RegularOrientation) {
    northing = -x;
    easting = -y;
  } else {
    easting = x;
    northing = y;
  }
  const double cx = (easting - p.x_offset) / p.a;
  const double cy = (northing - p.y_offset) / p.a;
  const double radius_squared = fma(cx, cx, cy * cy);
  if (!(radius_squared > 0.0) || !isfinite(radius_squared))
    return RowResult::kOutsideLimits;
  const double r_norm = sqrt(radius_squared);
  const double D = atan2(-cx, -cy) / p.n;
  const double log_cone_power =
      p.log_tan_half_p + (p.log_r0_norm - log(r_norm)) / p.n;
  const double T = -inverse_log_tangent(log_cone_power);
  double sin_t, cos_t, sin_d, cos_d;
  sincos(T, &sin_t, &cos_t);
  sincos(D, &sin_d, &cos_d);
  double U;
  if (!checked_asin(fma(p.cos_alpha_c, sin_t,
                         -p.sin_alpha_c * cos_t * cos_d),
                    &U))
    return RowResult::kOutsideLimits;
  double sin_u, cos_u;
  sincos(U, &sin_u, &cos_u);
  if (!(cos_u > 0.0)) return RowResult::kOutsideLimits;
  double V;
  if (!checked_asin(cos_t * sin_d / cos_u, &V))
    return RowResult::kOutsideLimits;
  if (!(sin_u > -1.0 && sin_u < 1.0)) return RowResult::kOutsideLimits;
  const double psi =
      (0.5 * (log1p(sin_u) - log1p(-sin_u)) - p.log_k) / p.B;
  const double conformal = inverse_log_tangent(-psi);
  const double phi = krovak_exact_conformal_to_geodetic(conformal);
  if (!isfinite(phi)) return RowResult::kNumericalFailure;
  const double lam = -V / p.B;
  const double lon = snap_boundary(represented_longitude(lam, p),
                                   p.forward_lon_min, p.forward_lon_max);
  const double lat = snap_boundary(phi * kRadiansToDegrees,
                                   p.forward_lat_min, p.forward_lat_max);
  if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
  if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

template <uint32_t Method, int Mode, typename Parameters>
__global__ __launch_bounds__(32, 1) void
specialized_inverse_small_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count, Parameters parameters) {
  const size_t row = threadIdx.x;
  if (row >= count) return;

  // Preserve exact in-place execution: both ordinates are read before either
  // output is written. The ABI has already rejected partial overlap.
  const double first = x[row];
  const double second = y[row];
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else if constexpr (Method == kOmercMethod) {
    status = static_cast<uint8_t>(omerc_inverse(
        first, second, parameters, &out_first, &out_second));
  } else {
    status = static_cast<uint8_t>(krovak_inverse<Mode == 0>(
        first, second, parameters, &out_first, &out_second));
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    out_first = NAN;
    out_second = NAN;
  }
  out_x[row] = out_first;
  out_y[row] = out_second;
  status_out[row] = status;
}

template <bool RegularOrientation>
__device__ __forceinline__ void krovak_inverse_exact_contiguous_row(
    size_t row, const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out) {
  // Both inputs precede either store so exact in-place execution remains safe.
  const double first = x[row];
  const double second = y[row];
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    constexpr ExactKrovakInverseParameters<RegularOrientation> parameters{};
    status = static_cast<uint8_t>(krovak_inverse<RegularOrientation>(
        first, second, parameters, &out_first, &out_second));
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    out_first = NAN;
    out_second = NAN;
  }
  out_x[row] = out_first;
  out_y[row] = out_second;
  status_out[row] = status;
}

template <bool RegularOrientation>
__global__ __launch_bounds__(32, 1) void
krovak_inverse_exact_small_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out) {
  const size_t row = threadIdx.x;
  krovak_inverse_exact_contiguous_row<RegularOrientation>(
      row, x, y, out_x, out_y, status_out);
}

template <bool RegularOrientation>
__global__ __launch_bounds__(kThreads) void
krovak_inverse_exact_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  krovak_inverse_exact_contiguous_row<RegularOrientation>(
      row, x, y, out_x, out_y, status_out);
}

template <bool RegularOrientation>
__global__ __launch_bounds__(kThreads) void krovak_inverse_exact_descriptor_kernel(
    cugeo_proj_device_io io) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;
  const double first = cugeo_proj_load64(io.x, row);
  const double second = cugeo_proj_load64(io.y, row);
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;
  if (!cugeo_proj_valid_at(io.has_input_validity ? &io.input_validity : nullptr,
                        row)) {
    status = CUGEO_PROJ_ROW_NULL_INPUT;
  } else if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    constexpr ExactKrovakInverseParameters<RegularOrientation> parameters{};
    status = static_cast<uint8_t>(krovak_inverse<RegularOrientation>(
        first, second, parameters, &out_first, &out_second));
  }
  if (status != CUGEO_PROJ_ROW_OK) out_first = out_second = NAN;
  cugeo_proj_store64(io.out_x, row, out_first);
  cugeo_proj_store64(io.out_y, row, out_second);
  cugeo_proj_status_at(io.status, row, status);
}

template <int Profile>
__device__ __forceinline__ RowResult omerc_inverse_exact_profile(
    double x, double y, double* out_lon, double* out_lat) {
  // These are the exact immutable values lowered for the two registered
  // Hotine profiles. Keeping them in the code eliminates the 168-byte
  // by-value parameter payload from latency-sensitive one-warp launches.
  // The ordinary descriptor kernel remains the fallback for every other
  // layout and continues to consume the prepared values directly.
  if constexpr (Profile == 0) {
    const OmercInverseParameters parameters{
        0x1.854a640000000p+22,  0x1.4f21a3cdaaf9ap-4,
        0x1.003600a4c90fbp+0,   0x1.001dc5e8eb707p+0,
        -0x1.16a9cb1a3434fp-2, 0x1.ecad549b8aacep-1,
        -0x1.8be67f97becbdp-2, 0x1.d82fa4d4a4137p-1,
        0.0,                    -0x1.36387999e7850p+0,
        0x1.36e15bf7ced91p+21, -0x1.09bf674395810p+22,
        -90.42,                 -82.13,
        41.69,                  48.32,
        100000.0,               850000.0,
        100000.0,               900000.0,
        0x1.7601764fd86ccp-9,
    };
    return omerc_inverse<true>(x, y, parameters, out_lon, out_lat);
  } else {
    const OmercInverseParameters parameters{
        0x1.854a640000000p+22, 0x1.4f21a3cdaaf9ap-4,
        0x1.002fedd132f50p+0,  0x1.003e8fd876331p+0,
        0x1.5dc95eb2f9174p-1,  0x1.75e3b41d41f0bp-1,
        0x1.0000000000000p+0,  0x1.1a62633145c07p-54,
        0x1.9236ad36c9e8cp+0,  -0x1.7096f0988e5efp+0,
        0x1.3d62000000000p+21, 0x1.24f8000000000p+20,
        5.96,                   10.49,
        45.82,                  47.81,
        2450000.0,              2870000.0,
        1040000.0,              1340000.0,
        0x1.932ae5b1279e6p-9,
    };
    return omerc_inverse<true>(x, y, parameters, out_lon, out_lat);
  }
}

template <int Profile>
__global__ __launch_bounds__(32, 1) void omerc_inverse_exact_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out) {
  const size_t row = threadIdx.x;
  const double first = x[row];
  const double second = y[row];
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    status = static_cast<uint8_t>(omerc_inverse_exact_profile<Profile>(
        first, second, &out_first, &out_second));
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    out_first = NAN;
    out_second = NAN;
  }
  out_x[row] = out_first;
  out_y[row] = out_second;
  status_out[row] = status;
}

template <int Profile>
__global__ __launch_bounds__(32, 1) void omerc_inverse_exact_descriptor_kernel(
    cugeo_proj_device_io io) {
  const size_t row = threadIdx.x;
  if (row >= io.x.count) return;
  const double first = cugeo_proj_load64(io.x, row);
  const double second = cugeo_proj_load64(io.y, row);
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;
  if (!cugeo_proj_valid_at(io.has_input_validity ? &io.input_validity : nullptr,
                        row)) {
    status = CUGEO_PROJ_ROW_NULL_INPUT;
  } else if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    status = static_cast<uint8_t>(omerc_inverse_exact_profile<Profile>(
        first, second, &out_first, &out_second));
  }
  if (status != CUGEO_PROJ_ROW_OK) out_first = out_second = NAN;
  cugeo_proj_store64(io.out_x, row, out_first);
  cugeo_proj_store64(io.out_y, row, out_second);
  cugeo_proj_status_at(io.status, row, status);
}

template <bool SweepX>
__device__ __forceinline__ RowResult geos_forward(
    double lon, double lat, const GeosParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p)) return static_cast<RowResult>(
        cugeo_proj_geographic_bound_status(lon, lat));
  const double phi = lat * kDegreesToRadians;
  if (fabs(phi) > kHalfPi) return RowResult::kOutOfDomain;
  const double lam = normalized_delta_longitude(lon, p.lam0);
  const double phi_gc = atan((p.r_pol2 / p.r_eq2) * tan(phi));
  double sin_phi_gc, cos_phi_gc;
  sincos(phi_gc, &sin_phi_gc, &cos_phi_gc);
  const double eccentric_term =
      ((p.r_eq2 - p.r_pol2) / p.r_eq2) * cos_phi_gc * cos_phi_gc;
  const double radius_denominator = 1.0 - eccentric_term;
  if (!(radius_denominator > 0.0)) return RowResult::kNumericalFailure;
  const double r_earth = sqrt(p.r_pol2 / radius_denominator);
  double sin_lam, cos_lam;
  sincos(lam, &sin_lam, &cos_lam);
  const double vx = r_earth * cos_phi_gc * cos_lam;
  const double vy = r_earth * cos_phi_gc * sin_lam;
  const double vz = r_earth * sin_phi_gc;
  const double sx = p.H - vx;
  // This FMA is the exact ellipsoid reduction of the full CGMS visibility
  // predicate. A negative value is behind the limb and is never clamped.
  const double visibility = fma(p.H, vx, -p.r_eq2);
  if (!isfinite(visibility)) return RowResult::kNumericalFailure;
  if (visibility < 0.0) return RowResult::kOutOfDomain;
  double x_angle, y_angle;
  if constexpr (SweepX) {
    x_angle = atan2(vy, hypot(sx, vz));
    y_angle = atan2(vz, sx);
  } else {
    x_angle = atan2(vy, sx);
    y_angle = atan2(vz, hypot(sx, vy));
  }
  const double x = fma(p.h, x_angle, p.x0);
  const double y = fma(p.h, y_angle, p.y0);
  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

template <bool SweepX>
__device__ __forceinline__ RowResult geos_inverse(
    double x, double y, const GeosParameters& p, double* out_lon,
    double* out_lat) {
  if (!projected_domain(x, y, p)) return RowResult::kOutsideLimits;
  const double x_angle = (x - p.x0) / p.h;
  const double y_angle = (y - p.y0) / p.h;
  if (!(fabs(x_angle) < kHalfPi && fabs(y_angle) < kHalfPi))
    return RowResult::kOutsideLimits;
  double sin_x, cos_x, sin_y, cos_y;
  sincos(x_angle, &sin_x, &cos_x);
  sincos(y_angle, &sin_y, &cos_y);
  const double vx = cos_y * cos_x;
  const double vy = SweepX ? sin_x : cos_y * sin_x;
  const double vz = SweepX ? cos_x * sin_y : sin_y;
  const double ac =
      fma(vz * vz, p.ellipsoid_ratio, fma(vx, vx, vy * vy));
  if (!(ac > 0.0) || !isfinite(ac)) return RowResult::kNumericalFailure;
  const double vx2 = vx * vx;
  const double vx2_error = fma(vx, vx, -vx2);
  const double ac_c = ac * p.normalized_c;
  const double ac_c_error = fma(ac, p.normalized_c, -ac_c);
  const double disc_hi = vx2 - ac_c;
  const double disc_lo = ((vx2 - disc_hi) - ac_c) + vx2_error - ac_c_error;
  const double discriminant = disc_hi + disc_lo;
  if (!isfinite(discriminant)) return RowResult::kNumericalFailure;
  // The inverse is ill-conditioned at the tangent. Preparation supplies the
  // independently qualified unit-vector discriminant floor; the row kernel
  // rejects the near-limb band that cannot meet the physical error budget.
  // PROJ rejects only a ray that misses the ellipsoid, a negative one.
  if (discriminant < p.minimum_discriminant) {
    return discriminant < 0.0 ? RowResult::kOutOfDomain
                              : RowResult::kOutsideLimits;
  }
  const double ray_scale = p.H * (vx - sqrt(discriminant)) / ac;
  const double px = p.H - ray_scale * vx;
  const double py = ray_scale * vy;
  const double pz = ray_scale * vz;
  const double horizontal_squared = fma(px, px, py * py);
  if (!(horizontal_squared > 0.0) || !isfinite(horizontal_squared) ||
      !isfinite(ray_scale))
    return RowResult::kNumericalFailure;
  const double horizontal = sqrt(horizontal_squared);
  const double lam = atan2(py, px);
  const double phi = atan((pz * p.r_eq2) / (horizontal * p.r_pol2));
  const double lon = snap_boundary(represented_longitude(lam, p),
                                   p.forward_lon_min, p.forward_lon_max);
  const double lat = snap_boundary(phi * kRadiansToDegrees,
                                   p.forward_lat_min, p.forward_lat_max);
  if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
  if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

template <uint32_t Method, uint32_t Direction, int Mode, typename Parameters>
__global__ __launch_bounds__(kThreads) void specialized_kernel(
    cugeo_proj_device_io io, Parameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;
  // Load both inputs before either output write for exact in-place execution.
  const double first = cugeo_proj_load64(io.x, row);
  const double second = cugeo_proj_load64(io.y, row);
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;
  if (!cugeo_proj_valid_at(io.has_input_validity ? &io.input_validity : nullptr,
                        row)) {
    status = CUGEO_PROJ_ROW_NULL_INPUT;
  } else if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    RowResult result;
    if constexpr (Method == kOmercMethod) {
      result = Direction == 1
                   ? omerc_forward(first, second, parameters, &out_first,
                                   &out_second)
                   : omerc_inverse(first, second, parameters, &out_first,
                                   &out_second);
    } else if constexpr (Method == kKrovakMethod) {
      result = Direction == 1
                   ? krovak_forward<Mode == 0>(first, second, parameters,
                                               &out_first, &out_second)
                   : krovak_inverse<Mode == 0>(
                         first, second, parameters, &out_first, &out_second);
    } else {
      result = Direction == 1
                   ? geos_forward<Mode == 0>(first, second, parameters,
                                             &out_first, &out_second)
                   : geos_inverse<Mode == 0>(first, second, parameters,
                                             &out_first, &out_second);
    }
    status = static_cast<uint8_t>(result);
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    out_first = NAN;
    out_second = NAN;
  }
  cugeo_proj_store64(io.out_x, row, out_first);
  cugeo_proj_store64(io.out_y, row, out_second);
  cugeo_proj_status_at(io.status, row, status);
}

template <uint32_t Method, uint32_t Direction, int Mode, typename Parameters>
cudaError_t launch(cugeo_proj_device_io io, const Parameters& p, unsigned blocks,
                   cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  specialized_kernel<Method, Direction, Mode, Parameters>
      <<<blocks, kThreads, 0, stream>>>(io, p);
  return cugeo_proj_cuda_launch_result();
}

__host__ bool small_all_valid_contiguous(cugeo_proj_device_io io) {
  return io.x.count > 0 && io.x.count <= 32 && !io.has_input_validity &&
         !io.has_output_validity &&
         io.x.stride_bytes == sizeof(double) &&
         io.y.stride_bytes == sizeof(double) &&
         io.out_x.stride_bytes == sizeof(double) &&
         io.out_y.stride_bytes == sizeof(double) &&
         io.status.stride_bytes == sizeof(uint8_t);
}

__host__ bool krovak_all_valid_contiguous(cugeo_proj_device_io io) {
  return io.x.count > 0 && !io.has_input_validity &&
         !io.has_output_validity &&
         io.x.stride_bytes == sizeof(double) &&
         io.y.stride_bytes == sizeof(double) &&
         io.out_x.stride_bytes == sizeof(double) &&
         io.out_y.stride_bytes == sizeof(double) &&
         io.status.stride_bytes == sizeof(uint8_t);
}

template <uint32_t Method, int Mode, typename Parameters>
cudaError_t launch_small_inverse(cugeo_proj_device_io io, const Parameters& p,
                                 cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  const auto* x = reinterpret_cast<const double*>(
      static_cast<const char*>(io.x.data) + io.x.offset_bytes);
  const auto* y = reinterpret_cast<const double*>(
      static_cast<const char*>(io.y.data) + io.y.offset_bytes);
  auto* out_x = reinterpret_cast<double*>(
      static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
  auto* out_y = reinterpret_cast<double*>(
      static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
  auto* status = io.status.data + io.status.offset_bytes;
  specialized_inverse_small_contiguous_kernel<Method, Mode>
      <<<1, 32, 0, stream>>>(x, y, out_x, out_y, status, io.x.count, p);
  return cugeo_proj_cuda_launch_result();
}

template <int Profile>
cudaError_t launch_small_omerc_exact(cugeo_proj_device_io io,
                                     cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (!small_all_valid_contiguous(io)) {
    omerc_inverse_exact_descriptor_kernel<Profile>
        <<<1, 32, 0, stream>>>(io);
    return cugeo_proj_cuda_launch_result();
  }
  const auto* x = reinterpret_cast<const double*>(
      static_cast<const char*>(io.x.data) + io.x.offset_bytes);
  const auto* y = reinterpret_cast<const double*>(
      static_cast<const char*>(io.y.data) + io.y.offset_bytes);
  auto* out_x = reinterpret_cast<double*>(
      static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
  auto* out_y = reinterpret_cast<double*>(
      static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
  auto* status = io.status.data + io.status.offset_bytes;
  omerc_inverse_exact_contiguous_kernel<Profile>
      <<<1, static_cast<unsigned>(io.x.count), 0, stream>>>(x, y, out_x, out_y,
                                                            status);
  return cugeo_proj_cuda_launch_result();
}

template <bool RegularOrientation>
cudaError_t launch_exact_krovak_small_inverse(cugeo_proj_device_io io,
                                              cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  const auto* x = reinterpret_cast<const double*>(
      static_cast<const char*>(io.x.data) + io.x.offset_bytes);
  const auto* y = reinterpret_cast<const double*>(
      static_cast<const char*>(io.y.data) + io.y.offset_bytes);
  auto* out_x = reinterpret_cast<double*>(
      static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
  auto* out_y = reinterpret_cast<double*>(
      static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
  auto* status = io.status.data + io.status.offset_bytes;
  krovak_inverse_exact_small_contiguous_kernel<RegularOrientation>
      <<<1, static_cast<unsigned>(io.x.count), 0, stream>>>(x, y, out_x, out_y,
                                                           status);
  return cugeo_proj_cuda_launch_result();
}

template <bool RegularOrientation>
cudaError_t launch_exact_krovak_inverse(cugeo_proj_device_io io, unsigned blocks,
                                        cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (!krovak_all_valid_contiguous(io)) {
    krovak_inverse_exact_descriptor_kernel<RegularOrientation>
        <<<blocks, kThreads, 0, stream>>>(io);
    return cugeo_proj_cuda_launch_result();
  }
  const auto* x = reinterpret_cast<const double*>(
      static_cast<const char*>(io.x.data) + io.x.offset_bytes);
  const auto* y = reinterpret_cast<const double*>(
      static_cast<const char*>(io.y.data) + io.y.offset_bytes);
  auto* out_x = reinterpret_cast<double*>(
      static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
  auto* out_y = reinterpret_cast<double*>(
      static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
  auto* status = io.status.data + io.status.offset_bytes;
  krovak_inverse_exact_contiguous_kernel<RegularOrientation>
      <<<blocks, kThreads, 0, stream>>>(x, y, out_x, out_y, status, io.x.count);
  return cugeo_proj_cuda_launch_result();
}

template <uint32_t Method, int Mode, typename Parameters>
cudaError_t launch_direction(cugeo_proj_device_io io, const Parameters& p,
                             uint32_t direction, unsigned blocks,
                             cudaStream_t stream) {
  if (direction == 1) return launch<Method, 1, Mode>(io, p, blocks, stream);
  if (direction == 2) return launch<Method, 2, Mode>(io, p, blocks, stream);
  return cudaErrorInvalidValue;
}

__host__ bool launch_shape(cugeo_proj_device_io io, unsigned* blocks,
                           unsigned* validity_blocks) {
  const size_t block_count =
      io.x.count / kThreads + (io.x.count % kThreads != 0);
  if (block_count > static_cast<size_t>(std::numeric_limits<int>::max()))
    return false;
  *blocks = static_cast<unsigned>(block_count);
  *validity_blocks = 0;
  if (!io.has_output_validity) return true;
  if (io.x.count >
      std::numeric_limits<size_t>::max() - io.output_validity.bit_offset)
    return false;
  const size_t end_bit = io.output_validity.bit_offset + io.x.count;
  const size_t first_byte = io.output_validity.bit_offset / 8;
  const size_t last_byte = end_bit / 8 + (end_bit % 8 != 0);
  const size_t byte_count = last_byte - first_byte;
  const size_t validity_count =
      byte_count / kThreads + (byte_count % kThreads != 0);
  if (validity_count > static_cast<size_t>(std::numeric_limits<int>::max()))
    return false;
  *validity_blocks = static_cast<unsigned>(validity_count);
  return true;
}

OmercParameters load_omerc(const cugeo_proj_cuda_plan& plan) {
  return OmercParameters{
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_SEMI_MAJOR_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_ECCENTRICITY],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_B],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_NORMALIZED_A],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_H],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_SINE_GAMMA_ZERO],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_COSINE_GAMMA_ZERO],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_SINE_GAMMA_C],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_COSINE_GAMMA_C],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_U_OFFSET],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_ADJUSTED_CENTRAL_MERIDIAN_RADIANS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_FALSE_EASTING_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_FALSE_NORTHING_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_METHOD_VARIANT],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_AZIMUTH_INITIAL_LINE_RADIANS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_RECTIFIED_GRID_ANGLE_RADIANS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_FORWARD_LONGITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_FORWARD_LONGITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_FORWARD_LATITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_FORWARD_LATITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_INVERSE_X_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_INVERSE_X_MAX_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_INVERSE_Y_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_MERCATOR_INVERSE_Y_MAX_METRES],
      0.0};
}

KrovakParameters load_krovak(const cugeo_proj_cuda_plan& plan) {
  return KrovakParameters{
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_SEMI_MAJOR_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_ECCENTRICITY],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_B],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_SCALE_FACTOR],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_CONE_CONSTANT],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_NORMALIZED_ORIGIN_RADIUS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_TANGENT_HALF_P],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_SINE_ALPHA_C],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_COSINE_ALPHA_C],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_CENTRAL_MERIDIAN_RADIANS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_X_OFFSET_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_Y_OFFSET_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_ORIENTATION],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_EASTING_AXIS_SIGN],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_NORTHING_AXIS_SIGN],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_OFFSET_CONVENTION],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_FORWARD_LONGITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_FORWARD_LONGITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_FORWARD_LATITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_FORWARD_LATITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_INVERSE_X_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_INVERSE_X_MAX_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_INVERSE_Y_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_KROVAK_INVERSE_Y_MAX_METRES],
      0.0,   0.0,   0.0};
}

GeosParameters load_geos(const cugeo_proj_cuda_plan& plan) {
  return GeosParameters{
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_SEMI_MAJOR_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_SATELLITE_HEIGHT_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_SATELLITE_DISTANCE_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_EQUATORIAL_RADIUS_SQUARED],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_POLAR_RADIUS_SQUARED],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_CENTRAL_MERIDIAN_RADIANS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_FALSE_EASTING_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_FALSE_NORTHING_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_SWEEP_AXIS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_MINIMUM_UNIT_VECTOR_DISCRIMINANT],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_FORWARD_LONGITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_FORWARD_LONGITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_FORWARD_LATITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_FORWARD_LATITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_INVERSE_X_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_INVERSE_X_MAX_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_INVERSE_Y_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_GEOSTATIONARY_INVERSE_Y_MAX_METRES],
      0.0,   0.0};
}

}  // namespace

#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
extern "C" cudaError_t cugeo_proj_qualification_configure_specialized(
    CugeoProjQualificationSolverRecord* records, uint32_t record_count,
    uint32_t forced_iteration_cap, cudaStream_t stream) {
  return cugeo_proj_qualification_configure_translation_unit(
      records, record_count, forced_iteration_cap, stream);
}
#endif

// Accepts a plan whose header, parameters and variant the specialized launch
// can run; returns cudaErrorInvalidValue otherwise.
extern "C" cudaError_t cugeo_proj_validate_specialized(const cugeo_proj_cuda_plan* plan) {
  if (plan == nullptr || plan->argument_layout_version != CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION ||
      (plan->direction != 1 && plan->direction != 2)) {
    return cudaErrorInvalidValue;
  }
  if (plan->method == kOmercMethod) {
    const OmercParameters p = load_omerc(*plan);
    if (!valid_parameters(p)) return cudaErrorInvalidValue;
    if ((plan->variant != CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_MERCATOR_VARIANT_A &&
         plan->variant != CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_MERCATOR_VARIANT_B) ||
        p.variant != static_cast<double>(plan->variant)) {
      return cudaErrorInvalidValue;
    }
  } else if (plan->method == kKrovakMethod) {
    const KrovakParameters p = load_krovak(*plan);
    if (!valid_parameters(p)) return cudaErrorInvalidValue;
    if ((plan->variant != CUGEO_PROJ_CUDA_VARIANT_KROVAK_ORIENTATION_REGULAR &&
         plan->variant !=
             CUGEO_PROJ_CUDA_VARIANT_KROVAK_ORIENTATION_NORTH_ORIENTED) ||
        p.orientation != static_cast<double>(plan->variant)) {
      return cudaErrorInvalidValue;
    }
  } else if (plan->method == kGeosMethod) {
    const GeosParameters p = load_geos(*plan);
    if (!valid_parameters(p)) return cudaErrorInvalidValue;
    if ((plan->variant != CUGEO_PROJ_CUDA_VARIANT_GEOSTATIONARY_SWEEP_X &&
         plan->variant != CUGEO_PROJ_CUDA_VARIANT_GEOSTATIONARY_SWEEP_Y) ||
        p.sweep != static_cast<double>(plan->variant)) {
      return cudaErrorInvalidValue;
    }
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

extern "C" cudaError_t cugeo_proj_launch_specialized(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream) {
  if (io.x.count == 0) return cudaSuccess;
  unsigned blocks, validity_blocks;
  if (!launch_shape(io, &blocks, &validity_blocks))
    return cudaErrorInvalidConfiguration;
  cudaError_t result;
  if (plan->method == kOmercMethod) {
    OmercParameters p = load_omerc(*plan);
    p.log_H = std::log(p.H);
    if (plan->direction == 2 && io.x.count <= 32) {
      result = plan->variant == CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_MERCATOR_VARIANT_A
                   ? launch_small_omerc_exact<0>(io, stream)
                   : launch_small_omerc_exact<1>(io, stream);
    } else {
      result = launch_direction<kOmercMethod, 0>(io, p, plan->direction,
                                                 blocks, stream);
    }
  } else if (plan->method == kKrovakMethod) {
    KrovakParameters p = load_krovak(*plan);
    p.log_tan_half_p = std::log(p.tan_half_p);
    p.log_r0_norm = std::log(p.r0_norm);
    p.log_k = std::log(p.k);
    if (plan->variant == CUGEO_PROJ_CUDA_VARIANT_KROVAK_ORIENTATION_REGULAR) {
      if (plan->direction == 2) {
        result = io.x.count <= 32 && krovak_all_valid_contiguous(io)
                     ? launch_exact_krovak_small_inverse<true>(io, stream)
                     : launch_exact_krovak_inverse<true>(io, blocks, stream);
      } else {
        result = launch_direction<kKrovakMethod, 0>(io, p, plan->direction,
                                                    blocks, stream);
      }
    } else {
      if (plan->direction == 2) {
        result = io.x.count <= 32 && krovak_all_valid_contiguous(io)
                     ? launch_exact_krovak_small_inverse<false>(io, stream)
                     : launch_exact_krovak_inverse<false>(io, blocks, stream);
      } else {
        result = launch_direction<kKrovakMethod, 1>(io, p, plan->direction,
                                                    blocks, stream);
      }
    }
  } else if (plan->method == kGeosMethod) {
    GeosParameters p = load_geos(*plan);
    p.ellipsoid_ratio = p.r_eq2 / p.r_pol2;
    const double a_over_H = p.a / p.H;
    p.normalized_c = std::fma(-a_over_H, a_over_H, 1.0);
    if (plan->variant == CUGEO_PROJ_CUDA_VARIANT_GEOSTATIONARY_SWEEP_X)
      result = launch_direction<kGeosMethod, 0>(io, p, plan->direction, blocks,
                                                stream);
    else
      result = launch_direction<kGeosMethod, 1>(io, p, plan->direction, blocks,
                                                stream);
  } else {
    return cudaErrorInvalidValue;
  }
  if (result != cudaSuccess) return result;
  if (io.has_output_validity) {
    CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
    cugeo_proj_validity_kernel<<<validity_blocks, kThreads, 0, stream>>>(io);
    result = cugeo_proj_cuda_launch_result();
  }
  return result;
}
