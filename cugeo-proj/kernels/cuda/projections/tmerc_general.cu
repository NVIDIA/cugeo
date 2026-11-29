// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT

// Native fp64 general Transverse Mercator (Poder/Engsager order 6).
//
// The series, its Clenshaw summation and the closed Engsager guard are adapted
// from PROJ's tmerc.cpp and NVIDIA RAPIDS cuProj.
// Modified for prepared arbitrary ellipsoids and origins, native signed linear
// units, explicit domains, PROJ's closed Engsager guard, strided buffers,
// validity, row status, exact in-place use, and caller-owned CUDA streams.
// See THIRD_PARTY_NOTICES.md.

#include "../common/runtime.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;
constexpr double kInternationalFootToMetre = 0.3048;
constexpr double kUsSurveyFootToMetre = 1200.0 / 3937.0;
constexpr double kEngsagerCeLimit = 2.623395162778;
constexpr unsigned kThreads = 256;
constexpr uint32_t kForward = 1;
constexpr uint32_t kInverse = 2;
// cugeo_proj_cuda_plan::parameters layout version 2 for method 1,
// variant=CUGEO_PROJ_CUDA_VARIANT_UTM_GENERAL_TMERC:
//
//   0  a                         semi-major axis, metres
//   1  f                         positive ellipsoidal flattening
//   2  k0                        central scale factor
//   3  lam0                      longitude of origin, radians
//   4  phi0                      latitude of origin, radians
//   5  x0                        false easting, metres
//   6  y0                        false northing, metres
//   7  x_unit_to_metre           signed native easting unit -> metres
//   8  y_unit_to_metre           signed native northing unit -> metres
//   9  forward_lon_min           represented input longitude, degrees
//  10  forward_lon_max
//  11  forward_lat_min           input latitude, degrees
//  12  forward_lat_max
//  13  inverse_x_min             projected input in native signed x units
//  14  inverse_x_max
//  15  inverse_y_min             projected input in native signed y units
//  16  inverse_y_max
//  17  Qn                        prepared normalized meridian quadrant
//  18  Zb                        prepared normalized origin northing
//  19..24 cgb                    Gaussian -> geodetic coefficients
//  25..30 cbg                    geodetic -> Gaussian coefficients
//  31..36 utg                    ellipsoidal -> spherical coefficients
//  37..42 gtu                    spherical -> ellipsoidal coefficients
//  43  forward_delta_lon_min     normalized longitude delta, degrees
//  44  forward_delta_lon_max
//  45  normalized_easting_limit  closed |Ce| limit (PROJ: 2.623395162778)
//  46  lam0_degrees              exact degree-form origin for edge tests
//  47  origin_meridian           prepared Z + Clenshaw(gtu, 2Z)
//
// Geographic ordinates are longitude-latitude degrees. Projected ordinates
// are in the selected CRS's native signed units. A negative unit factor
// represents a westing or southing axis while retaining x/y component order.
struct TmercParameters {
  double a;
  double f;
  double k0;
  double lam0;
  double phi0;
  double x0;
  double y0;
  double x_unit_to_metre;
  double y_unit_to_metre;
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
  double inverse_x_min;
  double inverse_x_max;
  double inverse_y_min;
  double inverse_y_max;
  double qn;
  double zb;
  double cgb[6];
  double cbg[6];
  double utg[6];
  double gtu[6];
  double forward_delta_lon_min;
  double forward_delta_lon_max;
  double normalized_easting_limit;
  double lam0_degrees;
  double origin_meridian;
};

// Direction-specific launch blocks keep unused setup values and coefficient
// families out of the kernel parameter bank. This matches the structure of
// the mathematical operation and avoids loading the full lowering record in
// every row.
struct ForwardKernelParameters {
  double a_qn;
  double x0;
  double y0;
  double metre_to_x_unit;
  double metre_to_y_unit;
  double origin_meridian;
  double cbg[6];
  double gtu[6];
  double lam0_degrees;
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
  double forward_delta_lon_min;
  double forward_delta_lon_max;
  double normalized_easting_limit;
};

struct InverseKernelParameters {
  double normalized_per_metre;
  double x0;
  double y0;
  double x_unit_to_metre;
  double y_unit_to_metre;
  double origin_meridian;
  double cgb[6];
  double utg[6];
  double lam0_degrees;
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
  double forward_delta_lon_min;
  double forward_delta_lon_max;
  double normalized_easting_limit;
  double inverse_x_min;
  double inverse_x_max;
  double inverse_y_min;
  double inverse_y_max;
};

enum class RowResult : uint8_t {
  kOk = CUGEO_PROJ_ROW_OK,
  kOutOfDomain = CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
  kOutsideLimits = CUGEO_PROJ_ROW_OUTSIDE_LIMITS,
  kNumericalFailure = CUGEO_PROJ_ROW_NUMERICAL_FAILURE,
};

__host__ inline bool host_finite(double value) {
  return std::isfinite(value);
}

__host__ inline bool ordered_finite(double lower, double upper) {
  return host_finite(lower) && host_finite(upper) && lower <= upper;
}

__host__ inline bool nearly_equal(double actual, double expected) {
  return std::abs(actual - expected) <=
         64.0 * DBL_EPSILON * std::max(1.0, std::abs(expected));
}

__host__ bool supported_signed_unit(double value) {
  if (!host_finite(value) || value == 0.0) return false;
  const double magnitude = std::abs(value);
  return nearly_equal(magnitude, 1.0) ||
         nearly_equal(magnitude, kInternationalFootToMetre) ||
         nearly_equal(magnitude, kUsSurveyFootToMetre);
}

__host__ double host_gatg(const double* coefficients, double angle) {
  const double two_angle = 2.0 * angle;
  const double recurrence = 2.0 * std::cos(two_angle);
  double previous_previous = 0.0;
  double previous = coefficients[5];
  double current = 0.0;
  for (int coefficient = 4; coefficient >= 0; --coefficient) {
    current = -previous_previous + recurrence * previous +
              coefficients[coefficient];
    previous_previous = previous;
    previous = current;
  }
  return angle + previous * std::sin(two_angle);
}

__host__ double host_clenshaw_real(const double* coefficients,
                                   double argument) {
  const double recurrence = 2.0 * std::cos(argument);
  double previous_previous = 0.0;
  double previous = coefficients[5];
  double current = 0.0;
  for (int coefficient = 4; coefficient >= 0; --coefficient) {
    current = -previous_previous + recurrence * previous +
              coefficients[coefficient];
    previous_previous = previous;
    previous = current;
  }
  return std::sin(argument) * previous;
}

__host__ void expected_coefficients(double flattening, double scale,
                                    TmercParameters* expected) {
  const double n = flattening / (2.0 - flattening);
  const double n2 = n * n;
  const double n3 = n2 * n;
  const double n4 = n2 * n2;
  const double n5 = n4 * n;
  const double n6 = n3 * n3;

  expected->qn = scale / (1.0 + n) *
                 (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
  expected->cgb[0] =
      n * (2.0 + n * (-2.0 / 3.0 +
                      n * (-2.0 + n * (116.0 / 45.0 +
                                       n * (26.0 / 45.0 +
                                            n * (-2854.0 / 675.0))))));
  expected->cgb[1] =
      n2 * (7.0 / 3.0 +
            n * (-8.0 / 5.0 +
                 n * (-227.0 / 45.0 +
                      n * (2704.0 / 315.0 + n * (2323.0 / 945.0)))));
  expected->cgb[2] =
      n3 * (56.0 / 15.0 +
            n * (-136.0 / 35.0 +
                 n * (-1262.0 / 105.0 + n * (73814.0 / 2835.0))));
  expected->cgb[3] =
      n4 * (4279.0 / 630.0 +
            n * (-332.0 / 35.0 + n * (-399572.0 / 14175.0)));
  expected->cgb[4] =
      n5 * (4174.0 / 315.0 + n * (-144838.0 / 6237.0));
  expected->cgb[5] = n6 * (601676.0 / 22275.0);

  expected->cbg[0] =
      n * (-2.0 +
           n * (2.0 / 3.0 +
                n * (4.0 / 3.0 +
                     n * (-82.0 / 45.0 +
                          n * (32.0 / 45.0 + n * (4642.0 / 4725.0))))));
  expected->cbg[1] =
      n2 * (5.0 / 3.0 +
            n * (-16.0 / 15.0 +
                 n * (-13.0 / 9.0 +
                      n * (904.0 / 315.0 + n * (-1522.0 / 945.0)))));
  expected->cbg[2] =
      n3 * (-26.0 / 15.0 +
            n * (34.0 / 21.0 +
                 n * (8.0 / 5.0 + n * (-12686.0 / 2835.0))));
  expected->cbg[3] =
      n4 * (1237.0 / 630.0 +
            n * (-12.0 / 5.0 + n * (-24832.0 / 14175.0)));
  expected->cbg[4] =
      n5 * (-734.0 / 315.0 + n * (109598.0 / 31185.0));
  expected->cbg[5] = n6 * (444337.0 / 155925.0);

  expected->utg[0] =
      n * (-0.5 +
           n * (2.0 / 3.0 +
                n * (-37.0 / 96.0 +
                     n * (1.0 / 360.0 +
                          n * (81.0 / 512.0 + n * (-96199.0 / 604800.0))))));
  expected->utg[1] =
      n2 * (-1.0 / 48.0 +
            n * (-1.0 / 15.0 +
                 n * (437.0 / 1440.0 +
                      n * (-46.0 / 105.0 + n * (1118711.0 / 3870720.0)))));
  expected->utg[2] =
      n3 * (-17.0 / 480.0 +
            n * (37.0 / 840.0 +
                 n * (209.0 / 4480.0 + n * (-5569.0 / 90720.0))));
  expected->utg[3] =
      n4 * (-4397.0 / 161280.0 +
            n * (11.0 / 504.0 + n * (830251.0 / 7257600.0)));
  expected->utg[4] =
      n5 * (-4583.0 / 161280.0 + n * (108847.0 / 3991680.0));
  expected->utg[5] = n6 * (-20648693.0 / 638668800.0);

  expected->gtu[0] =
      n * (0.5 +
           n * (-2.0 / 3.0 +
                n * (5.0 / 16.0 +
                     n * (41.0 / 180.0 +
                          n * (-127.0 / 288.0 + n * (7891.0 / 37800.0))))));
  expected->gtu[1] =
      n2 * (13.0 / 48.0 +
            n * (-3.0 / 5.0 +
                 n * (557.0 / 1440.0 +
                      n * (281.0 / 630.0 + n * (-1983433.0 / 1935360.0)))));
  expected->gtu[2] =
      n3 * (61.0 / 240.0 +
            n * (-103.0 / 140.0 +
                 n * (15061.0 / 26880.0 + n * (167603.0 / 181440.0))));
  expected->gtu[3] =
      n4 * (49561.0 / 161280.0 +
            n * (-179.0 / 168.0 + n * (6601661.0 / 7257600.0)));
  expected->gtu[4] =
      n5 * (34729.0 / 80640.0 + n * (-3418889.0 / 1995840.0));
  expected->gtu[5] = n6 * (212378941.0 / 319334400.0);
}

__host__ bool valid_parameters(const TmercParameters& p) {
  if (!host_finite(p.a) || p.a <= 0.0 || !host_finite(p.f) || p.f <= 0.0 ||
      p.f >= 1.0 || !host_finite(p.k0) || p.k0 <= 0.0 ||
      !host_finite(p.lam0) || !host_finite(p.lam0_degrees) ||
      !nearly_equal(p.lam0, p.lam0_degrees * kDegreesToRadians) ||
      !host_finite(p.phi0) ||
      p.phi0 < -0.5 * kPi || p.phi0 > 0.5 * kPi ||
      !host_finite(p.x0) || !host_finite(p.y0) ||
      !supported_signed_unit(p.x_unit_to_metre) ||
      !supported_signed_unit(p.y_unit_to_metre) ||
      !ordered_finite(p.forward_lon_min, p.forward_lon_max) ||
      !ordered_finite(p.forward_lat_min, p.forward_lat_max) ||
      !ordered_finite(p.inverse_x_min, p.inverse_x_max) ||
      !ordered_finite(p.inverse_y_min, p.inverse_y_max) ||
      !ordered_finite(p.forward_delta_lon_min, p.forward_delta_lon_max) ||
      p.forward_lon_min < -180.0 || p.forward_lon_max > 180.0 ||
      p.forward_lon_max - p.forward_lon_min > 360.0 + 64.0 * DBL_EPSILON ||
      p.forward_lat_min < -90.0 || p.forward_lat_max > 90.0 ||
      p.forward_delta_lon_min < -180.0 ||
      p.forward_delta_lon_max > 180.0 || !host_finite(p.qn) || p.qn <= 0.0 ||
      !host_finite(p.zb) || !host_finite(p.normalized_easting_limit) ||
      !nearly_equal(p.normalized_easting_limit, kEngsagerCeLimit) ||
      !host_finite(p.origin_meridian)) {
    return false;
  }
  if (!nearly_equal(p.forward_delta_lon_min + p.lam0_degrees,
                    p.forward_lon_min) ||
      !nearly_equal(p.forward_delta_lon_max + p.lam0_degrees,
                    p.forward_lon_max)) {
    return false;
  }

  TmercParameters expected{};
  expected_coefficients(p.f, p.k0, &expected);
  if (!nearly_equal(p.qn, expected.qn)) return false;
  for (int coefficient = 0; coefficient < 6; ++coefficient) {
    if (!host_finite(p.cgb[coefficient]) ||
        !host_finite(p.cbg[coefficient]) ||
        !host_finite(p.utg[coefficient]) ||
        !host_finite(p.gtu[coefficient]) ||
        !nearly_equal(p.cgb[coefficient], expected.cgb[coefficient]) ||
        !nearly_equal(p.cbg[coefficient], expected.cbg[coefficient]) ||
        !nearly_equal(p.utg[coefficient], expected.utg[coefficient]) ||
        !nearly_equal(p.gtu[coefficient], expected.gtu[coefficient])) {
      return false;
    }
  }
  const double gaussian_origin = host_gatg(p.cbg, p.phi0);
  const double expected_origin_meridian =
      gaussian_origin + host_clenshaw_real(p.gtu, 2.0 * gaussian_origin);
  const double expected_zb =
      -p.qn * expected_origin_meridian;
  return nearly_equal(p.zb, expected_zb) &&
         nearly_equal(p.origin_meridian, expected_origin_meridian);
}

__device__ __forceinline__ double gatg(const double* coefficients,
                                        double angle, double cos_two_angle,
                                        double sin_two_angle) {
  const double recurrence = 2.0 * cos_two_angle;
  double previous_previous = 0.0;
  double previous = coefficients[5];
  double current;
#pragma unroll
  for (int coefficient = 4; coefficient >= 0; --coefficient) {
    current = -previous_previous + recurrence * previous +
              coefficients[coefficient];
    previous_previous = previous;
    previous = current;
  }
  return angle + previous * sin_two_angle;
}

__device__ __forceinline__ void clenshaw_complex(
    const double* coefficients, double sin_argument_real,
    double cos_argument_real, double sinh_argument_imaginary,
    double cosh_argument_imaginary, double* out_real, double* out_imaginary) {
  const double recurrence_real =
      2.0 * cos_argument_real * cosh_argument_imaginary;
  const double recurrence_imaginary =
      -2.0 * sin_argument_real * sinh_argument_imaginary;
  double real = coefficients[5];
  double imaginary = 0.0;
  double previous_real = 0.0;
  double previous_imaginary = 0.0;
#pragma unroll
  for (int coefficient = 4; coefficient >= 0; --coefficient) {
    const double previous_previous_real = previous_real;
    const double previous_previous_imaginary = previous_imaginary;
    previous_real = real;
    previous_imaginary = imaginary;
    real = -previous_previous_real + recurrence_real * previous_real -
           recurrence_imaginary * previous_imaginary +
           coefficients[coefficient];
    imaginary = -previous_previous_imaginary +
                recurrence_imaginary * previous_real +
                recurrence_real * previous_imaginary;
  }
  const double multiplier_real =
      sin_argument_real * cosh_argument_imaginary;
  const double multiplier_imaginary =
      cos_argument_real * sinh_argument_imaginary;
  *out_real = multiplier_real * real - multiplier_imaginary * imaginary;
  *out_imaginary =
      multiplier_real * imaginary + multiplier_imaginary * real;
}

__device__ __forceinline__ double normalized_delta_longitude_degrees(
    double longitude_degrees, double origin_degrees) {
  double delta = longitude_degrees - origin_degrees;
  if (delta > 180.0 || delta < -180.0) {
    delta = fmod(delta + 180.0, 360.0);
    if (delta < 0.0) delta += 360.0;
    delta -= 180.0;
  }
  return delta;
}

__device__ __forceinline__ double snap_tolerance(double lower, double upper) {
  return 64.0 * DBL_EPSILON * fmax(1.0, fmax(fabs(lower), fabs(upper)));
}

__device__ __forceinline__ double snap_boundary(double value, double lower,
                                                 double upper,
                                                 double tolerance) {
  if (value >= lower && value <= upper) return value;
  if (value < lower && lower - value <= tolerance) return lower;
  if (value > upper && value - upper <= tolerance) return upper;
  return value;
}

__device__ __forceinline__ double snap_boundary(double value, double lower,
                                                 double upper) {
  return snap_boundary(value, lower, upper, snap_tolerance(lower, upper));
}

__device__ __forceinline__ double narrow_sinh(double value) {
  // The x^9/9! remainder after this polynomial is below 4.1e-17 throughout
  // the narrow lane.  The fallback retains the full Engsager inverse domain.
  constexpr double kNarrowLimit = 0.0625;
  if (fabs(value) > kNarrowLimit) return sinh(value);
  const double squared = value * value;
  return value *
         fma(squared,
             fma(squared, fma(squared, 1.0 / 5040.0, 1.0 / 120.0),
                 1.0 / 6.0),
             1.0);
}

template <typename Parameters>
__device__ __forceinline__ bool geographic_domain(
    double longitude, double latitude, const Parameters& p,
    double* delta_radians) {
  if (longitude < p.forward_lon_min || longitude > p.forward_lon_max ||
      latitude < p.forward_lat_min || latitude > p.forward_lat_max) {
    return false;
  }
  const double delta_degrees =
      normalized_delta_longitude_degrees(longitude, p.lam0_degrees);
  *delta_radians = delta_degrees * kDegreesToRadians;
  return delta_degrees >= p.forward_delta_lon_min &&
         delta_degrees <= p.forward_delta_lon_max;
}

__device__ __forceinline__ bool projected_domain(
    double x, double y, const InverseKernelParameters& p) {
  return x >= p.inverse_x_min && x <= p.inverse_x_max &&
         y >= p.inverse_y_min && y <= p.inverse_y_max;
}

// PROJ's exact_e_fwd (src/projections/tmerc.cpp, PROJ 9.8.1) of a latitude
// and a longitude delta from the origin, in radians: the normalized northing
// and easting after the Clenshaw correction, and the easting before it.
__device__ __forceinline__ void engsager_forward(
    double latitude_radians, double longitude_delta,
    const ForwardKernelParameters& p, double* northing, double* easting,
    double* uncorrected_easting) {
  double sin_two_latitude;
  double cos_two_latitude;
  sincos(2.0 * latitude_radians, &sin_two_latitude, &cos_two_latitude);
  double gaussian_latitude =
      gatg(p.cbg, latitude_radians, cos_two_latitude, sin_two_latitude);
  double sin_gaussian_latitude;
  double cos_gaussian_latitude;
  double sin_longitude_delta;
  double cos_longitude_delta;
  sincos(gaussian_latitude, &sin_gaussian_latitude,
         &cos_gaussian_latitude);
  sincos(longitude_delta, &sin_longitude_delta, &cos_longitude_delta);
  const double product = cos_gaussian_latitude * cos_longitude_delta;
  gaussian_latitude = atan2(sin_gaussian_latitude, product);
  const double inverse_denominator =
      rsqrt(sin_gaussian_latitude * sin_gaussian_latitude +
            product * product);
  const double tangent_easting = sin_longitude_delta *
                                  cos_gaussian_latitude *
                                  inverse_denominator;
  double normalized_easting = asinh(tangent_easting);
  *uncorrected_easting = normalized_easting;

  const double twice_inverse = 2.0 * inverse_denominator;
  const double twice_inverse_squared =
      twice_inverse * inverse_denominator;
  const double real_product = product * twice_inverse_squared;
  const double sin_argument_real =
      sin_gaussian_latitude * real_product;
  const double cos_argument_real = product * real_product - 1.0;
  const double sinh_argument_imaginary =
      tangent_easting * twice_inverse;
  const double cosh_argument_imaginary =
      twice_inverse_squared - 1.0;
  double latitude_correction;
  double easting_correction;
  clenshaw_complex(p.gtu, sin_argument_real, cos_argument_real,
                   sinh_argument_imaginary, cosh_argument_imaginary,
                   &latitude_correction, &easting_correction);
  *northing = gaussian_latitude + latitude_correction;
  *easting = normalized_easting + easting_correction;
}

// The status of a finite row outside the profile's geographic box: PROJ's own
// rejection when its input preparation rejects the row or exact_e_fwd's
// corrected normalized easting exceeds the closed limit; otherwise the
// implementation limit. Within kCeMargin of the limit the arithmetic cannot
// decide PROJ's outcome, and the row keeps the implementation limit.
__device__ __forceinline__ RowResult outside_box_status(
    double longitude, double latitude, const ForwardKernelParameters& p) {
  constexpr double kCeMargin = 1e-12;
  if (cugeo_proj_reference_rejects_geographic(longitude, latitude)) {
    return RowResult::kOutOfDomain;
  }
  const double delta =
      normalized_delta_longitude_degrees(longitude, p.lam0_degrees) *
      kDegreesToRadians;
  double northing, easting, uncorrected_easting;
  engsager_forward(latitude * kDegreesToRadians, delta, p, &northing,
                   &easting, &uncorrected_easting);
  return isfinite(easting) &&
                 fabs(easting) > p.normalized_easting_limit + kCeMargin
             ? RowResult::kOutOfDomain
             : RowResult::kOutsideLimits;
}

__device__ __forceinline__ RowResult forward_row(
    double longitude, double latitude, const ForwardKernelParameters& p,
    double* out_x, double* out_y) {
  double longitude_delta;
  if (!geographic_domain(longitude, latitude, p, &longitude_delta)) {
    return outside_box_status(longitude, latitude, p);
  }
  double gaussian_latitude, normalized_easting, uncorrected_easting;
  engsager_forward(latitude * kDegreesToRadians, longitude_delta, p,
                   &gaussian_latitude, &normalized_easting,
                   &uncorrected_easting);
  if (!isfinite(uncorrected_easting)) return RowResult::kNumericalFailure;
  if (fabs(uncorrected_easting) > p.normalized_easting_limit) {
    return RowResult::kOutOfDomain;
  }

  const double easting_metres =
      fma(p.a_qn, normalized_easting, p.x0);
  const double northing_metres =
      fma(p.a_qn, gaussian_latitude - p.origin_meridian, p.y0);
  const double x = easting_metres * p.metre_to_x_unit;
  const double y = northing_metres * p.metre_to_y_unit;
  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

__device__ __forceinline__ RowResult inverse_row(
    double x, double y, const InverseKernelParameters& p, double* out_longitude,
    double* out_latitude) {
  if (!projected_domain(x, y, p)) return RowResult::kOutsideLimits;

  double gaussian_latitude =
      (y * p.y_unit_to_metre - p.y0) * p.normalized_per_metre +
      p.origin_meridian;
  double normalized_easting =
      (x * p.x_unit_to_metre - p.x0) * p.normalized_per_metre;
  if (!isfinite(gaussian_latitude) || !isfinite(normalized_easting)) {
    return RowResult::kNumericalFailure;
  }
  if (fabs(normalized_easting) > p.normalized_easting_limit) {
    return RowResult::kOutOfDomain;
  }

  double sin_argument_real;
  double cos_argument_real;
  sincos(2.0 * gaussian_latitude, &sin_argument_real, &cos_argument_real);
  const double exponential = exp(2.0 * normalized_easting);
  const double half_inverse = 0.5 / exponential;
  const double sinh_argument_imaginary = 0.5 * exponential - half_inverse;
  const double cosh_argument_imaginary = 0.5 * exponential + half_inverse;
  double latitude_correction;
  double easting_correction;
  clenshaw_complex(p.utg, sin_argument_real, cos_argument_real,
                   sinh_argument_imaginary, cosh_argument_imaginary,
                   &latitude_correction, &easting_correction);
  gaussian_latitude += latitude_correction;
  normalized_easting += easting_correction;

  double sin_gaussian_latitude;
  double cos_gaussian_latitude;
  sincos(gaussian_latitude, &sin_gaussian_latitude,
         &cos_gaussian_latitude);
  const double sinh_easting = narrow_sinh(normalized_easting);
  const double longitude_delta = atan2(sinh_easting, cos_gaussian_latitude);
  // The prepared |Ce| guard bounds sinh_easting, so the overflow-scaling
  // machinery in general hypot is unnecessary here.
  const double modulus =
      sqrt(fma(sinh_easting, sinh_easting,
               cos_gaussian_latitude * cos_gaussian_latitude));
  gaussian_latitude = atan2(sin_gaussian_latitude, modulus);
  const double temporary =
      2.0 * modulus / (sinh_easting * sinh_easting + 1.0);
  const double latitude_radians =
      gatg(p.cgb, gaussian_latitude, temporary * modulus - 1.0,
           sin_gaussian_latitude * temporary);

  // The delta snaps with the tolerance the host applies to the recovered
  // longitude, 64 eps scaled by the longitude interval's bounds, so both snap
  // the same deviation from a zone edge. Host and device recover the
  // longitude with different rounding, so their statuses can still differ
  // for a deviation within that rounding of the tolerance.
  const double delta_degrees =
      snap_boundary(longitude_delta * kRadiansToDegrees,
                    p.forward_delta_lon_min, p.forward_delta_lon_max,
                    snap_tolerance(p.forward_lon_min, p.forward_lon_max));
  const double latitude =
      snap_boundary(latitude_radians * kRadiansToDegrees,
                    p.forward_lat_min, p.forward_lat_max);
  if (delta_degrees < p.forward_delta_lon_min ||
      delta_degrees > p.forward_delta_lon_max ||
      latitude < p.forward_lat_min || latitude > p.forward_lat_max) {
    return RowResult::kOutsideLimits;
  }
  // Parameter validation proves that the registered longitude interval is
  // the origin-shifted delta interval inside [-180, 180].  The inverse delta
  // is already in degrees and cannot cross an antimeridian in this artifact.
  double longitude = delta_degrees + p.lam0_degrees;
  longitude = snap_boundary(longitude, p.forward_lon_min,
                            p.forward_lon_max);
  *out_longitude = longitude;
  *out_latitude = latitude;
  return RowResult::kOk;
}

constexpr uint32_t kDerivedForward = 3;

template <uint32_t Direction, typename Parameters>
__global__ __launch_bounds__(kThreads) void tmerc_general_kernel(
    cugeo_proj_device_io io, Parameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;

  // Load both inputs before either output write so exact in-place x/y layouts
  // are safe. The common ABI layer rejects partial overlap.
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
    if constexpr (Direction == kForward) {
      result = forward_row(first, second, parameters, &out_first, &out_second);
    } else if constexpr (Direction == kDerivedForward) {
      const double longitude = snap_boundary(first, parameters.forward_lon_min,
                                              parameters.forward_lon_max);
      const double latitude = snap_boundary(second, parameters.forward_lat_min,
                                             parameters.forward_lat_max);
      result = forward_row(longitude, latitude, parameters, &out_first, &out_second);
    } else {
      result = inverse_row(first, second, parameters, &out_first, &out_second);
    }
    status = static_cast<uint8_t>(result);
  }
  if (status != CUGEO_PROJ_ROW_OK) out_first = out_second = NAN;
  cugeo_proj_store64(io.out_x, row, out_first);
  cugeo_proj_store64(io.out_y, row, out_second);
  cugeo_proj_status_at(io.status, row, status);
}

template <uint32_t Direction, typename Parameters>
__global__ __launch_bounds__(kThreads) void tmerc_general_contiguous_kernel(
    const double* input_x, const double* input_y, double* output_x,
    double* output_y, uint8_t* statuses, size_t count,
    Parameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const double first = input_x[row];
  const double second = input_y[row];
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    RowResult result;
    if constexpr (Direction == kForward) {
      result = forward_row(first, second, parameters, &out_first, &out_second);
    } else if constexpr (Direction == kDerivedForward) {
      const double longitude = snap_boundary(first, parameters.forward_lon_min,
                                              parameters.forward_lon_max);
      const double latitude = snap_boundary(second, parameters.forward_lat_min,
                                             parameters.forward_lat_max);
      result = forward_row(longitude, latitude, parameters, &out_first, &out_second);
    } else {
      result = inverse_row(first, second, parameters, &out_first, &out_second);
    }
    status = static_cast<uint8_t>(result);
  }
  if (status != CUGEO_PROJ_ROW_OK) out_first = out_second = NAN;
  output_x[row] = out_first;
  output_y[row] = out_second;
  statuses[row] = status;
}

bool contiguous_without_validity(const cugeo_proj_device_io& io) {
  return !io.has_input_validity && !io.has_output_validity &&
         io.x.stride_bytes == sizeof(double) &&
         io.y.stride_bytes == sizeof(double) &&
         io.out_x.stride_bytes == sizeof(double) &&
         io.out_y.stride_bytes == sizeof(double) && io.status.stride_bytes == 1;
}

template <uint32_t Direction, typename Parameters>
cudaError_t launch_projection(cugeo_proj_device_io io,
                              const Parameters& parameters,
                              unsigned blocks, cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (contiguous_without_validity(io)) {
    const auto* input_x = reinterpret_cast<const double*>(
        static_cast<const char*>(io.x.data) + io.x.offset_bytes);
    const auto* input_y = reinterpret_cast<const double*>(
        static_cast<const char*>(io.y.data) + io.y.offset_bytes);
    auto* output_x = reinterpret_cast<double*>(
        static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
    auto* output_y = reinterpret_cast<double*>(
        static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
    auto* statuses = reinterpret_cast<uint8_t*>(
        reinterpret_cast<char*>(io.status.data) + io.status.offset_bytes);
    tmerc_general_contiguous_kernel<Direction, Parameters>
        <<<blocks, kThreads, 0, stream>>>(input_x, input_y, output_x, output_y,
                                         statuses, io.x.count, parameters);
  } else {
    tmerc_general_kernel<Direction, Parameters>
        <<<blocks, kThreads, 0, stream>>>(io, parameters);
  }
  return cugeo_proj_cuda_launch_result();
}

TmercParameters load_parameters(const cugeo_proj_cuda_plan& plan) {
  const double* values = plan.parameters;
  TmercParameters parameters{};
  parameters.a = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_SEMI_MAJOR_METRES];
  parameters.f = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FLATTENING];
  parameters.k0 = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_SCALE_FACTOR];
  parameters.lam0 = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_CENTRAL_MERIDIAN_RADIANS];
  parameters.phi0 = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_LATITUDE_ORIGIN_RADIANS];
  parameters.x0 = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FALSE_EASTING_METRES];
  parameters.y0 = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FALSE_NORTHING_METRES];
  parameters.x_unit_to_metre = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_X_UNIT_TO_METRE];
  parameters.y_unit_to_metre = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_Y_UNIT_TO_METRE];
  parameters.forward_lon_min = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_LONGITUDE_MIN_DEGREES];
  parameters.forward_lon_max = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_LONGITUDE_MAX_DEGREES];
  parameters.forward_lat_min = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_LATITUDE_MIN_DEGREES];
  parameters.forward_lat_max = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_LATITUDE_MAX_DEGREES];
  parameters.inverse_x_min = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_INVERSE_X_MIN];
  parameters.inverse_x_max = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_INVERSE_X_MAX];
  parameters.inverse_y_min = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_INVERSE_Y_MIN];
  parameters.inverse_y_max = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_INVERSE_Y_MAX];
  parameters.qn = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_NORMALIZED_MERIDIAN_QUADRANT];
  parameters.zb = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_NORMALIZED_ORIGIN_NORTHING];
  for (int coefficient = 0; coefficient < 6; ++coefficient) {
    parameters.cgb[coefficient] =
        values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_GAUSSIAN_TO_GEODETIC_0 + coefficient];
    parameters.cbg[coefficient] =
        values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_GEODETIC_TO_GAUSSIAN_0 + coefficient];
    parameters.utg[coefficient] =
        values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_ELLIPSOIDAL_TO_SPHERICAL_0 + coefficient];
    parameters.gtu[coefficient] =
        values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_SPHERICAL_TO_ELLIPSOIDAL_0 + coefficient];
  }
  parameters.forward_delta_lon_min = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_DELTA_LONGITUDE_MIN_DEGREES];
  parameters.forward_delta_lon_max = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_FORWARD_DELTA_LONGITUDE_MAX_DEGREES];
  parameters.normalized_easting_limit = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_NORMALIZED_EASTING_LIMIT];
  parameters.lam0_degrees = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_CENTRAL_MERIDIAN_DEGREES];
  parameters.origin_meridian = values[CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_ORIGIN_MERIDIAN];
  return parameters;
}

}  // namespace

// Accepts a plan whose header, parameters and variant the tmerc_general launch
// can run; returns cudaErrorInvalidValue otherwise.
extern "C" cudaError_t cugeo_proj_validate_tmerc_general(const cugeo_proj_cuda_plan* plan) {
  if (plan == nullptr ||
      plan->argument_layout_version != CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION ||
      plan->method != CUGEO_PROJ_CUDA_UTM ||
      plan->variant != CUGEO_PROJ_CUDA_VARIANT_UTM_GENERAL_TMERC ||
      (plan->direction != kForward && plan->direction != kInverse)) {
    return cudaErrorInvalidValue;
  }

  const TmercParameters parameters = load_parameters(*plan);
  if (!valid_parameters(parameters)) return cudaErrorInvalidValue;
  return cudaSuccess;
}

extern "C" cudaError_t cugeo_proj_launch_tmerc_general(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream,
    int derived) {
  const TmercParameters parameters = load_parameters(*plan);
  if (io.x.count == 0) return cudaSuccess;

  const size_t block_count =
      io.x.count / kThreads + (io.x.count % kThreads != 0);
  if (block_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return cudaErrorInvalidConfiguration;
  }
  const unsigned blocks = static_cast<unsigned>(block_count);

  unsigned validity_blocks = 0;
  if (io.has_output_validity) {
    if (io.x.count >
        std::numeric_limits<size_t>::max() - io.output_validity.bit_offset) {
      return cudaErrorInvalidConfiguration;
    }
    const size_t end_bit = io.output_validity.bit_offset + io.x.count;
    const size_t first_byte = io.output_validity.bit_offset / 8;
    const size_t last_byte = end_bit == 0 ? 0 : (end_bit - 1) / 8;
    const size_t byte_count = last_byte - first_byte + 1;
    const size_t validity_block_count =
        byte_count / kThreads + (byte_count % kThreads != 0);
    if (validity_block_count >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
      return cudaErrorInvalidConfiguration;
    }
    validity_blocks = static_cast<unsigned>(validity_block_count);
  }

  cudaError_t result;
  if (plan->direction == kForward) {
    ForwardKernelParameters kernel_parameters{};
    kernel_parameters.a_qn = parameters.a * parameters.qn;
    kernel_parameters.x0 = parameters.x0;
    kernel_parameters.y0 = parameters.y0;
    kernel_parameters.metre_to_x_unit = 1.0 / parameters.x_unit_to_metre;
    kernel_parameters.metre_to_y_unit = 1.0 / parameters.y_unit_to_metre;
    kernel_parameters.origin_meridian = parameters.origin_meridian;
    kernel_parameters.lam0_degrees = parameters.lam0_degrees;
    kernel_parameters.forward_lon_min = parameters.forward_lon_min;
    kernel_parameters.forward_lon_max = parameters.forward_lon_max;
    kernel_parameters.forward_lat_min = parameters.forward_lat_min;
    kernel_parameters.forward_lat_max = parameters.forward_lat_max;
    kernel_parameters.forward_delta_lon_min =
        parameters.forward_delta_lon_min;
    kernel_parameters.forward_delta_lon_max =
        parameters.forward_delta_lon_max;
    kernel_parameters.normalized_easting_limit =
        parameters.normalized_easting_limit;
    for (int coefficient = 0; coefficient < 6; ++coefficient) {
      kernel_parameters.cbg[coefficient] = parameters.cbg[coefficient];
      kernel_parameters.gtu[coefficient] = parameters.gtu[coefficient];
    }
    result = derived
        ? launch_projection<kDerivedForward>(io, kernel_parameters, blocks, stream)
        : launch_projection<kForward>(io, kernel_parameters, blocks, stream);
  } else {
    InverseKernelParameters kernel_parameters{};
    kernel_parameters.normalized_per_metre =
        1.0 / (parameters.a * parameters.qn);
    kernel_parameters.x0 = parameters.x0;
    kernel_parameters.y0 = parameters.y0;
    kernel_parameters.x_unit_to_metre = parameters.x_unit_to_metre;
    kernel_parameters.y_unit_to_metre = parameters.y_unit_to_metre;
    kernel_parameters.origin_meridian = parameters.origin_meridian;
    kernel_parameters.lam0_degrees = parameters.lam0_degrees;
    kernel_parameters.forward_lon_min = parameters.forward_lon_min;
    kernel_parameters.forward_lon_max = parameters.forward_lon_max;
    kernel_parameters.forward_lat_min = parameters.forward_lat_min;
    kernel_parameters.forward_lat_max = parameters.forward_lat_max;
    kernel_parameters.forward_delta_lon_min =
        parameters.forward_delta_lon_min;
    kernel_parameters.forward_delta_lon_max =
        parameters.forward_delta_lon_max;
    kernel_parameters.normalized_easting_limit =
        parameters.normalized_easting_limit;
    kernel_parameters.inverse_x_min = parameters.inverse_x_min;
    kernel_parameters.inverse_x_max = parameters.inverse_x_max;
    kernel_parameters.inverse_y_min = parameters.inverse_y_min;
    kernel_parameters.inverse_y_max = parameters.inverse_y_max;
    for (int coefficient = 0; coefficient < 6; ++coefficient) {
      kernel_parameters.cgb[coefficient] = parameters.cgb[coefficient];
      kernel_parameters.utg[coefficient] = parameters.utg[coefficient];
    }
    result = launch_projection<kInverse>(io, kernel_parameters, blocks, stream);
  }
  if (result != cudaSuccess) return result;
  if (io.has_output_validity) {
    CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
    cugeo_proj_validity_kernel<<<validity_blocks, kThreads, 0, stream>>>(io);
    result = cugeo_proj_cuda_launch_result();
  }
  return result;
}
