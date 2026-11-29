// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The Poder/Engsager Transverse Mercator series is derived from PROJ.
// See THIRD_PARTY_NOTICES.md for attribution and license details.
#pragma once

#include <cugeo/proj/device_utm_experimental.h>
#include "route_row.cuh"

#include <cmath>
#include <cstdint>

namespace cugeo::proj::experimental::device_v1::detail {

inline constexpr double wgs84_semi_major_metres = 6378137.0;
inline constexpr double wgs84_flattening = 1.0 / 298.257223563;
inline constexpr double utm_scale = 0.9996;
inline constexpr double utm_false_easting_metres = 500000.0;
inline constexpr double utm_south_false_northing_metres = 10000000.0;
inline constexpr double pi = 3.141592653589793238462643383279502884;

struct coefficients final {
  double qn;
  double cgb[6];
  double cbg[6];
  double utg[6];
  double gtu[6];
};

#include "utm_coefficients.cuh"

__host__ __device__ inline bool supported_arithmetic(double value) noexcept {
  return value == static_cast<double>(CUGEO_PROJ_UTM_DOUBLE_ANGLE) ||
         value == static_cast<double>(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE) ||
         value == static_cast<double>(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT) ||
         value == static_cast<double>(CUGEO_PROJ_UTM_DOUBLE_ANGLE_FUSED) ||
         value == static_cast<double>(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_FUSED) ||
         value == static_cast<double>(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED) ||
         value == static_cast<double>(CUGEO_PROJ_UTM_DOUBLE_ANGLE_FUSED_LOOP) ||
         value == static_cast<double>(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_FUSED_LOOP) ||
         value == static_cast<double>(CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED_LOOP);
}

__host__ __device__ inline bool fused_arithmetic(unsigned value) noexcept {
  return value >= CUGEO_PROJ_UTM_DOUBLE_ANGLE_FUSED;
}

__host__ __device__ inline unsigned latitude_arithmetic(unsigned value) noexcept {
  return value >= CUGEO_PROJ_UTM_DOUBLE_ANGLE_FUSED_LOOP ? value - 6
      : (fused_arithmetic(value) ? value - 3 : value);
}

// refined_inverse keeps the inverse within the rounding that raster sampling
// at PROJ's recovered WGS84 coordinates tolerates: ordinary rows divide by
// a * Qn, and every row takes the compensated Gaussian-latitude norm and
// atan2, at about twice the inverse cost. Otherwise ordinary rows multiply by
// the folded reciprocal and every row takes native hypot and atan2, which meet
// the micrometre contract.
struct wgs84_ellipsoid final {
  static constexpr bool refined_inverse = true;
  __device__ static coefficients utm_coefficients() noexcept { return wgs84_coefficients(); }
};

struct grs80_ellipsoid final {
  static constexpr bool refined_inverse = false;
  __device__ static coefficients utm_coefficients() noexcept { return grs80_coefficients(); }
};

// A UTM zone on an ellipsoid with semi-major axis 6378137 metres, as WGS84
// and GRS80 have, and the ellipsoid's generated coefficients.
template <typename Ellipsoid>
struct zone_parameters final {
  static constexpr bool refined_inverse = Ellipsoid::refined_inverse;
  unsigned zone_value;
  bool south_value;
  unsigned arithmetic_value;

  __device__ coefficients coeffs() const noexcept { return Ellipsoid::utm_coefficients(); }
  __device__ unsigned arithmetic() const noexcept { return arithmetic_value; }
  __device__ unsigned zone() const noexcept { return zone_value; }
  __device__ bool south() const noexcept { return south_value; }
  __device__ double semi_major() const noexcept { return wgs84_semi_major_metres; }
  __device__ double false_easting() const noexcept { return utm_false_easting_metres; }
  __device__ double false_northing() const noexcept {
    return south_value ? utm_south_false_northing_metres : 0.0;
  }
};

using wgs84_zone_parameters = zone_parameters<wgs84_ellipsoid>;
using grs80_zone_parameters = zone_parameters<grs80_ellipsoid>;

struct descriptor_parameters final {
  static constexpr bool refined_inverse = true;
  const cugeo_proj_device_utm_descriptor& value;

  __device__ coefficients coeffs() const noexcept {
    coefficients result{};
    result.qn = value.qn;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      result.cgb[i] = value.gaussian_to_geodetic[i];
      result.cbg[i] = value.geodetic_to_gaussian[i];
      result.utg[i] = value.ellipsoidal_to_spherical[i];
      result.gtu[i] = value.spherical_to_ellipsoidal[i];
    }
    return result;
  }
  __device__ unsigned arithmetic() const noexcept { return value.arithmetic_profile; }
  __device__ unsigned zone() const noexcept { return value.zone; }
  __device__ bool south() const noexcept { return value.south != 0; }
  __device__ double semi_major() const noexcept { return value.semi_major_metres; }
  __device__ double false_easting() const noexcept { return value.false_easting_metres; }
  __device__ double false_northing() const noexcept { return value.false_northing_metres; }
};

__host__ __device__ inline double central_meridian(unsigned zone) noexcept {
  return -183.0 + 6.0 * zone;
}

__host__ __device__ inline double delta_longitude(double longitude,
                                                   double origin) noexcept {
  double delta = fmod(longitude - origin + 180.0, 360.0);
  if (delta < 0) delta += 360.0;
  return delta - 180.0;
}

// Separate rounding is significant when the complex series magnifies its input.
template <bool Precise = true>
__device__ __forceinline__ double multiply(double a, double b) noexcept {
  if constexpr (Precise) return __dmul_rn(a, b);
  return a * b;
}

__device__ __forceinline__ double normalize_radians(double longitude) noexcept {
  if (fabs(longitude) < pi + 1e-12) return longitude;
  longitude += pi;
  longitude -= multiply(2 * pi, floor(longitude / (2 * pi)));
  return longitude - pi;
}

__device__ __forceinline__ double meridian_radians(unsigned zone) noexcept {
  return __dsub_rn(__ddiv_rn(multiply(zone - 0.5, pi), 30.0), pi);
}

// The operands are bounded by one and cannot both approach underflow.
__device__ __forceinline__ double forward_hypot(double x, double y, bool fused) noexcept {
  const double a = fmax(fabs(x), fabs(y)), b = fmin(fabs(x), fabs(y));
  if (b <= multiply(a, 0x1p-54)) return a + b;
  if (fused) {
    const double delta = a - b;
    return 2 * b >= a ? sqrt(fma(2 * b, a, multiply(delta, delta)))
                      : sqrt(fma(a, a, multiply(b, b)));
  }
  const double root = sqrt(multiply(a, a) + multiply(b, b));
  double residual;
  // Borges' norm correction for the separately rounded reference norm:
  // https://arxiv.org/abs/1904.09481 (Algorithm 4).
  if (root <= 2 * b) {
    const double delta = root - b;
    residual = multiply(a, 2 * delta - a) +
               multiply(delta - 2 * (a - b), delta);
  } else {
    const double delta = root - a;
    residual = multiply(2 * delta, a - 2 * b) +
               (multiply(4 * delta - b, b) + multiply(delta, delta));
  }
  return root - residual / (2 * root);
}

#include "utm_trigonometry.cuh"

template <bool Precise = true>
__device__ __forceinline__ double gatg(const double* p, double b,
                                       double cos_2b, double sin_2b, bool fused) noexcept {
  const double r = 2.0 * cos_2b;
  double h2 = 0.0;
  double h1 = p[5];
  double h;
#pragma unroll
  for (int i = 4; i >= 0; --i) {
    h = Precise && fused ? fma(r, h1, -h2) + p[i]
                        : -h2 + multiply<Precise>(r, h1) + p[i];
    h2 = h1;
    h1 = h;
  }
  return Precise && fused ? fma(h1, sin_2b, b) : b + multiply<Precise>(h1, sin_2b);
}

template <bool Precise = true>
__device__ __forceinline__ void clenshaw_complex(
    const double* a, double sin_r, double cos_r, double sinh_i, double cosh_i,
    double* out_r, double* out_i, unsigned arithmetic) noexcept {
  const bool fused = fused_arithmetic(arithmetic);
  double r = multiply<Precise>(2.0 * cos_r, cosh_i);
  double im = multiply<Precise>(-2.0 * sin_r, sinh_i);
  double hr = a[5], hi = 0.0, hr1 = 0.0, hi1 = 0.0, hr2, hi2;
#pragma unroll
  for (int k = 4; k >= 0; --k) {
    hr2 = hr1;
    hi2 = hi1;
    hr1 = hr;
    hi1 = hi;
    if (Precise && fused) {
      hr = fma(-im, hi1, fma(r, hr1, -hr2)) + a[k];
      // The unrolled initial zero state contracts the other product.
      hi = k == 3 && arithmetic < CUGEO_PROJ_UTM_DOUBLE_ANGLE_FUSED_LOOP ? fma(im, hr1, multiply(r, hi1))
                  : fma(r, hi1, fma(im, hr1, -hi2));
    } else {
      hr = -hr2 + multiply<Precise>(r, hr1) - multiply<Precise>(im, hi1) + a[k];
      hi = -hi2 + multiply<Precise>(im, hr1) + multiply<Precise>(r, hi1);
    }
  }
  r = multiply<Precise>(sin_r, cosh_i);
  im = multiply<Precise>(cos_r, sinh_i);
  *out_r = Precise && fused ? fma(-im, hi, multiply(r, hr))
                            : multiply<Precise>(r, hr) - multiply<Precise>(im, hi);
  *out_i = Precise && fused ? fma(r, hi, multiply(im, hr))
                            : multiply<Precise>(r, hi) + multiply<Precise>(im, hr);
}

template <bool Precise, bool Normalized = false, typename Parameters>
__device__ __forceinline__ std::uint8_t forward_coordinates(
    double phi, double lambda, const Parameters& p, double* x, double* y) noexcept {
  const coefficients c = p.coeffs();
  // The map magnifies relative errors of these sines and cosines by up to
  // 1/(1 - (cos cn sin lambda)^2) <= 1/max(cos^2 lambda, sin^2 cn), where cn is
  // the conformal latitude, within 2^-8 of phi on WGS84 and GRS80. The factor
  // is at most 4 for |lambda| <= pi/3 or |phi| >= pi/6 + 2^-8, where 1.5 ulp
  // estimates move x and y by under 5e-8 m, and without bound elsewhere, where
  // the values are rounded correctly.
  const bool rounded = fabs(lambda) > pi / 3 && fabs(phi) < pi / 6 + 0x1p-8;
  double cn;
  if (!Precise || latitude_arithmetic(p.arithmetic()) == CUGEO_PROJ_UTM_DOUBLE_ANGLE) {
    double sine, cosine;
    if constexpr (Precise) precise_sincos(2 * phi, &sine, &cosine, rounded);
    else sincos(2 * phi, &sine, &cosine);
    cn = gatg<Precise>(c.cbg, phi, cosine, sine, fused_arithmetic(p.arithmetic()));
  } else {
    double sine, cosine;
    precise_sincos(phi, &sine, &cosine, rounded);
    cn = gatg<Precise>(c.cbg, phi, multiply<Precise>(cosine - sine, cosine + sine),
                multiply<Precise>(2 * sine, cosine), fused_arithmetic(p.arithmetic()));
  }
  double sin_cn, cos_cn, sin_lambda, cos_lambda;
  if constexpr (Precise) {
    precise_sincos(cn, &sin_cn, &cos_cn, rounded);
    precise_sincos(lambda, &sin_lambda, &cos_lambda, rounded);
  } else {
    sincos(cn, &sin_cn, &cos_cn);
    sincos(lambda, &sin_lambda, &cos_lambda);
  }
  const double product = multiply<Precise>(cos_cn, cos_lambda);
  cn = atan2(sin_cn, product);
  const double inv_denom = Precise ? 1.0 / forward_hypot(sin_cn, product, fused_arithmetic(p.arithmetic()))
                                   : rsqrt(sin_cn * sin_cn + product * product);
  const double tan_ce = multiply<Precise>(multiply<Precise>(sin_lambda, cos_cn), inv_denom);
  double ce = asinh(tan_ce);
  const double two_inv = 2.0 * inv_denom;
  const double two_inv_sq = multiply<Precise>(two_inv, inv_denom);
  const double tmp_r = multiply<Precise>(product, two_inv_sq);
  const double sin_r = multiply<Precise>(sin_cn, tmp_r);
  const double cos_r = Precise && fused_arithmetic(p.arithmetic())
      ? fma(product, tmp_r, -1.0) : multiply<Precise>(product, tmp_r) - 1.0;
  const double sinh_i = multiply<Precise>(tan_ce, two_inv);
  const double cosh_i = two_inv_sq - 1.0;
  double dcn, dce;
  clenshaw_complex<Precise>(c.gtu, sin_r, cos_r, sinh_i, cosh_i, &dcn, &dce, p.arithmetic());
  cn += dcn;
  ce += dce;
  if (!(fabs(ce) <= utm_maximum_conformal_easting)) return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN;
  if constexpr (Normalized) {
    *x = multiply(c.qn, ce);
    *y = multiply(c.qn, cn);
  } else if constexpr (Precise) {
    *x = p.false_easting() + multiply(p.semi_major(), multiply(c.qn, ce));
    *y = multiply(p.semi_major(), multiply(c.qn, cn)) + p.false_northing();
  } else {
    *x = p.false_easting() + p.semi_major() * c.qn * ce;
    *y = p.semi_major() * c.qn * cn + p.false_northing();
  }
  return isfinite(*x) && isfinite(*y) ? CUGEO_PROJ_ROW_FAILURE_NONE
                                         : CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
}

template <typename Parameters>
__device__ __forceinline__ std::uint8_t forward(double longitude, double latitude,
                                        const Parameters& p, double* x,
                                        double* y) noexcept {
  if (!supported_arithmetic(p.arithmetic())) return CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
  double phi = latitude * (pi / 180.0);
  double lambda = longitude * (pi / 180.0);
  if (!isfinite(phi) || !isfinite(lambda)) return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN;
  const double delta = delta_longitude(longitude, central_meridian(p.zone()));
  // Here the norm is bounded below by cos(3 degrees), independently of latitude.
  if (fabs(delta) <= 3 && fabs(phi) <= pi / 2 && fabs(lambda) <= 10)
    return forward_coordinates<false>(phi, delta * (pi / 180.0), p, x, y);
  cugeo_proj_device_route_step_v1 preparation{};
  preparation.left = CUGEO_PROJ_DEVICE_ROUTE_UNITS_RADIANS_V1;
  if (latitude_arithmetic(p.arithmetic()) == CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT)
    preparation.flags = CUGEO_PROJ_DEVICE_ROUTE_STEP_SOUTH_POLE_STRICT_V1;
  double height = 0;
  const auto prepared = route::prepare(preparation, lambda, phi, height);
  if (prepared != CUGEO_PROJ_ROW_FAILURE_NONE) return prepared;
  lambda = normalize_radians(__dsub_rn(lambda, meridian_radians(p.zone())));
  return forward_coordinates<true>(phi, lambda, p, x, y);
}

template <bool Precise, typename Parameters>
__device__ __forceinline__ std::uint8_t inverse_evaluate(double x, double y,
                                        const Parameters& p, double* longitude,
                                        double* latitude, double* delta_degrees = nullptr) noexcept {
  if (!supported_arithmetic(p.arithmetic())) return CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
  const coefficients c = p.coeffs();
  double cn, ce;
  if constexpr (Precise) {
    cn = multiply<Precise>(y - p.false_northing(), 1.0 / p.semi_major()) / c.qn;
    ce = multiply<Precise>(x - p.false_easting(), 1.0 / p.semi_major()) / c.qn;
  } else if constexpr (Parameters::refined_inverse) {
    cn = (y - p.false_northing()) / (p.semi_major() * c.qn);
    ce = (x - p.false_easting()) / (p.semi_major() * c.qn);
  } else {
    // Ordinary rows lie far inside the easting guard, so the product's
    // rounding cannot change a status.
    const double per_metre = 1.0 / (p.semi_major() * c.qn);
    cn = (y - p.false_northing()) * per_metre;
    ce = (x - p.false_easting()) * per_metre;
  }
  if (!isfinite(cn) || !(fabs(ce) <= utm_maximum_conformal_easting))
    return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN;
  double sin_r, cos_r;
  sincos(2.0 * cn, &sin_r, &cos_r);
  const double exp_2ce = exp(2.0 * ce);
  const double half_inv = 0.5 / exp_2ce;
  const double sinh_i = 0.5 * exp_2ce - half_inv;
  const double cosh_i = 0.5 * exp_2ce + half_inv;
  double dcn, dce;
  clenshaw_complex<Precise>(c.utg, sin_r, cos_r, sinh_i, cosh_i, &dcn, &dce, p.arithmetic());
  cn += dcn;
  ce += dce;
  double sin_cn, cos_cn;
  sincos(cn, &sin_cn, &cos_cn);
  const double sinh_ce = sinh(ce);
  ce = atan2(sinh_ce, cos_cn);
  double modulus;
  if constexpr (Parameters::refined_inverse) {
    modulus = inverse_hypot(sinh_ce, cos_cn);
    cn = latitude_atan2(sin_cn, modulus);
  } else {
    modulus = hypot(sinh_ce, cos_cn);
    cn = atan2(sin_cn, modulus);
  }
  double phi;
  if (!Precise || latitude_arithmetic(p.arithmetic()) == CUGEO_PROJ_UTM_DOUBLE_ANGLE) {
    const double tmp = 2.0 * modulus / (multiply<Precise>(sinh_ce, sinh_ce) + 1.0);
    phi = gatg<Precise>(c.cgb, cn, multiply<Precise>(tmp, modulus) - 1.0, multiply<Precise>(sin_cn, tmp), fused_arithmetic(p.arithmetic()));
  } else {
    const double rr = hypot(sin_cn, modulus);
    const double sine = sin_cn / rr, cosine = modulus / rr;
    phi = gatg<Precise>(c.cgb, cn, multiply<Precise>(cosine - sine, cosine + sine),
               multiply<Precise>(2 * sine, cosine), fused_arithmetic(p.arithmetic()));
  }
  *latitude = phi * (180.0 / pi);
  if (delta_degrees) *delta_degrees = ce * (180.0 / pi);
  *longitude = normalize_radians(ce + meridian_radians(p.zone())) * (180.0 / pi);
  return isfinite(*longitude) && isfinite(*latitude) ? CUGEO_PROJ_ROW_FAILURE_NONE
                                                        : CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
}

template <typename Parameters>
__device__ __forceinline__ std::uint8_t inverse(double x, double y,
    const Parameters& p, double* longitude, double* latitude) noexcept {
  const double radius = p.semi_major() * p.coeffs().qn;
  if (fabs(x - p.false_easting()) <= radius / 8 &&
      fabs(y - p.false_northing()) <= radius * 1.5)
    return inverse_evaluate<false>(x, y, p, longitude, latitude);
  return inverse_evaluate<true>(x, y, p, longitude, latitude);
}

template <typename Parameters>
__device__ __forceinline__ std::uint8_t transform_row(
    double a, double b, const Parameters& p, unsigned direction, double* out_x,
    double* out_y) noexcept {
  *out_x = NAN;
  *out_y = NAN;
  if (!isfinite(a) || !isfinite(b)) return CUGEO_PROJ_ROW_INVALID_INPUT;
  const auto cause = direction == CUGEO_PROJ_DEVICE_UTM_FORWARD
      ? forward(a, b, p, out_x, out_y) : inverse(a, b, p, out_x, out_y);
  if (cause == CUGEO_PROJ_ROW_FAILURE_NONE) return CUGEO_PROJ_ROW_OK;
  *out_x = *out_y = NAN;
  return route::step_failure_status(cause);
}

}  // namespace cugeo::proj::experimental::device_v1::detail
