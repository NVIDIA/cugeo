// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helmert device row functions: the experimental Q1.62 sine and cosine,
// buffer access, row domains, row epochs, geodetic and ECEF conversion, and
// the first-order Helmert matrix.
//
// Geodetic/ECEF conversion and the first-order Helmert matrix follow the
// corresponding EPSG methods and conventions.
//
// Modified for explicit EPSG method identity, Position Vector and Coordinate
// Frame conventions, static and coordinate-epoch rate evaluation, forward and
// inverse operation direction, mandatory height, optional per-row epoch,
// strided buffers, validity, bounded row domains and statuses,
// exact in-place execution, and caller-owned streams. Licensed under
// Apache-2.0; integration must retain the repository THIRD_PARTY_NOTICES entry.
// No PROJ source was copied. PROJ is used only as the independent test oracle.
#pragma once

#include "../helmert_plan.cuh"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;

enum class RowResult : uint8_t {
  kOk = CUGEO_PROJ_ROW_OK,
  kOutOfDomain = CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
  kNumericalFailure = CUGEO_PROJ_ROW_NUMERICAL_FAILURE,
};

// Experimental bounded Q1.62 sine/cosine alternative. The nearest-quadrant
// reduction leaves [-pi/4, pi/4];
// degree-17/18 Taylor polynomials then run entirely in signed Q1.62. This path
// is a separately named artifact and never substitutes itself for native fp64.
// Current selection evidence is specific to sm_89, at least 131072 rows, and
// a prepared input-longitude domain inside [-180, 180] degrees. Wider domains
// remain correct through the per-row native fallback but select the native
// artifact because mixed bounded/unbounded warps erase the measured gain.
using q62_t = long long;
using uq62_t = unsigned long long;
constexpr double kQ62Scale = 4611686018427387904.0;
constexpr double kQ62InverseScale =
    2.1684043449710088680149056017398834228515625e-19;

__device__ __forceinline__ q62_t q62_from_double(double value) {
  return __double2ll_rn(value * kQ62Scale);
}

__device__ __forceinline__ double q62_to_double(q62_t value) {
  return static_cast<double>(value) * kQ62InverseScale;
}

__device__ __forceinline__ q62_t q62_mul(q62_t a, q62_t b) {
  const bool negative = (a < 0) != (b < 0);
  const uq62_t ua = a < 0 ? 0ULL - static_cast<uq62_t>(a)
                           : static_cast<uq62_t>(a);
  const uq62_t ub = b < 0 ? 0ULL - static_cast<uq62_t>(b)
                           : static_cast<uq62_t>(b);
  const uq62_t lo = ua * ub;
  uq62_t hi = __umul64hi(ua, ub);
  const uq62_t rounded_lo = lo + (1ULL << 61);
  hi += rounded_lo < lo;
  const uq62_t magnitude = (hi << 2) | (rounded_lo >> 62);
  const q62_t result = static_cast<q62_t>(magnitude);
  return negative ? -result : result;
}

__device__ __forceinline__ void fixed_q62_sincos(double angle,
                                                  double* sin_out,
                                                  double* cos_out) {
  if (!(fabs(angle) <= kPi)) {
    sincos(angle, sin_out, cos_out);
    return;
  }
  const int quadrant = __double2int_rn(
      angle * 0.6366197723675813430755350534900574);
  const q62_t residual = q62_from_double(
      angle - static_cast<double>(quadrant) *
                  1.5707963267948966192313216916397514);
  const q62_t r2 = q62_mul(residual, residual);

  q62_t sin_horner = 12966LL;
  sin_horner = -3526632LL + q62_mul(r2, sin_horner);
  sin_horner = 740592679LL + q62_mul(r2, sin_horner);
  sin_horner = -115532457973LL + q62_mul(r2, sin_horner);
  sin_horner = 12708570377060LL + q62_mul(r2, sin_horner);
  sin_horner = -915017067148291LL + q62_mul(r2, sin_horner);
  sin_horner = 38430716820228232LL + q62_mul(r2, sin_horner);
  sin_horner = -768614336404564608LL + q62_mul(r2, sin_horner);
  sin_horner = 4611686018427387904LL + q62_mul(r2, sin_horner);

  q62_t cos_horner = -720LL;
  cos_horner = 220414LL + q62_mul(r2, cos_horner);
  cos_horner = -52899477LL + q62_mul(r2, cos_horner);
  cos_horner = 9627704831LL + q62_mul(r2, cos_horner);
  cos_horner = -1270857037706LL + q62_mul(r2, cos_horner);
  cos_horner = 114377133393536LL + q62_mul(r2, cos_horner);
  cos_horner = -6405119470038039LL + q62_mul(r2, cos_horner);
  cos_horner = 192153584101141152LL + q62_mul(r2, cos_horner);
  cos_horner = -2305843009213693952LL + q62_mul(r2, cos_horner);
  cos_horner = 4611686018427387904LL + q62_mul(r2, cos_horner);

  const q62_t sin_residual = q62_mul(residual, sin_horner);
  switch (quadrant & 3) {
    case 0:
      *sin_out = q62_to_double(sin_residual);
      *cos_out = q62_to_double(cos_horner);
      break;
    case 1:
      *sin_out = q62_to_double(cos_horner);
      *cos_out = q62_to_double(-sin_residual);
      break;
    case 2:
      *sin_out = q62_to_double(-sin_residual);
      *cos_out = q62_to_double(-cos_horner);
      break;
    default:
      *sin_out = q62_to_double(-cos_horner);
      *cos_out = q62_to_double(sin_residual);
      break;
  }
}

template <bool FixedQ62>
__device__ __forceinline__ void selected_sincos(double angle, double* sin_out,
                                                double* cos_out) {
  if constexpr (FixedQ62) {
    fixed_q62_sincos(angle, sin_out, cos_out);
  } else {
    sincos(angle, sin_out, cos_out);
  }
}

__device__ __forceinline__ double load64(const cugeo_proj_buffer& b, size_t i) {
  return *reinterpret_cast<const double*>(
      static_cast<const char*>(b.data) + b.offset_bytes + i * b.stride_bytes);
}

__device__ __forceinline__ void store64(const cugeo_proj_buffer& b, size_t i,
                                        double value) {
  *reinterpret_cast<double*>(static_cast<char*>(b.data) + b.offset_bytes +
                            i * b.stride_bytes) = value;
}

__device__ __forceinline__ bool valid_at(const cugeo_proj_bitmap& b, size_t i) {
  const size_t bit = b.bit_offset + i;
  return (b.data[bit / 8] >> (bit % 8)) & 1;
}

__device__ __forceinline__ void status_at(const cugeo_proj_status_buffer& b,
                                          size_t i, uint8_t value) {
  b.data[b.offset_bytes + i * b.stride_bytes] = value;
}

__device__ __forceinline__ bool geographic_domain(
    double lon, double lat, double h, const cugeo_proj_helmert_plan_v1& p) {
  bool longitude_in_domain =
      lon >= p.longitude_min_degrees && lon <= p.longitude_max_degrees;
  if (p.method_code == 1057) {
    // EPSG:8970 crosses the antimeridian.  Its forward plan accepts both the
    // continuous westward representation used by the EPSG extent
    // (-192.35..-63.88) and the equivalent canonical positive interval
    // (167.65..180).  ECEF-to-geodetic normalizes the target longitude, so the
    // inverse plan uses only the two canonical target-coordinate intervals.
    longitude_in_domain =
        p.direction == CUGEO_PROJ_HELMERT_FORWARD_V1
            ? ((lon >= -192.35 && lon <= -63.88) ||
               (lon >= 167.65 && lon <= 180.0))
            : ((lon >= -180.0 && lon <= -63.879) ||
               (lon >= 167.649 && lon <= 180.0));
  }
  return longitude_in_domain && lat >= p.latitude_min_degrees &&
         lat <= p.latitude_max_degrees && h >= p.height_min_metres &&
         h <= p.height_max_metres;
}

__device__ __forceinline__ bool epoch_for_row(
    const cugeo_proj_helmert_plan_v1& p, const cugeo_proj_helmert_io_v1& io,
    size_t row, double* epoch, double* dt) {
  if (p.epoch_mode == CUGEO_PROJ_HELMERT_STATIC_V1) {
    *epoch = p.reference_epoch_year;
    *dt = 0.0;
    return true;
  }
  *epoch = p.epoch_mode == CUGEO_PROJ_HELMERT_PLAN_EPOCH_V1
               ? p.coordinate_epoch_year
               : load64(io.epoch, row);
  if (!isfinite(*epoch) || *epoch < p.epoch_min_year ||
      *epoch > p.epoch_max_year) {
    return false;
  }
  *dt = *epoch - p.reference_epoch_year;
  return isfinite(*dt) && fabs(*dt) <= p.maximum_absolute_epoch_delta_years;
}

template <bool FixedQ62>
__device__ __forceinline__ bool geodetic_to_ecef(
    double lon_degrees, double lat_degrees, double height, double a, double es,
    double* x, double* y, double* z) {
  const double lon = lon_degrees * kDegreesToRadians;
  const double lat = lat_degrees * kDegreesToRadians;
  double sin_lat, cos_lat, sin_lon, cos_lon;
  selected_sincos<FixedQ62>(lat, &sin_lat, &cos_lat);
  selected_sincos<FixedQ62>(lon, &sin_lon, &cos_lon);
  const double w = fma(-es, sin_lat * sin_lat, 1.0);
  if (!(w > 0.0) || !isfinite(w)) return false;
  const double n = a / sqrt(w);
  *x = (n + height) * cos_lat * cos_lon;
  *y = (n + height) * cos_lat * sin_lon;
  *z = (fma(-es, n, n) + height) * sin_lat;
  return isfinite(*x) && isfinite(*y) && isfinite(*z);
}

__device__ __forceinline__ bool effective_parameters(
    const cugeo_proj_helmert_plan_v1& p, double dt, double* tx, double* ty,
    double* tz, double* rx, double* ry, double* rz, double* scale) {
  *tx = fma(p.dtx_metres_per_year, dt, p.tx_metres);
  *ty = fma(p.dty_metres_per_year, dt, p.ty_metres);
  *tz = fma(p.dtz_metres_per_year, dt, p.tz_metres);
  const double convention_sign =
      p.convention == CUGEO_PROJ_HELMERT_POSITION_VECTOR_V1 ? 1.0 : -1.0;
  *rx = convention_sign *
        fma(p.drx_arcseconds_per_year, dt, p.rx_arcseconds) *
        kArcsecondsToRadians;
  *ry = convention_sign *
        fma(p.dry_arcseconds_per_year, dt, p.ry_arcseconds) *
        kArcsecondsToRadians;
  *rz = convention_sign *
        fma(p.drz_arcseconds_per_year, dt, p.rz_arcseconds) *
        kArcsecondsToRadians;
  const double scale_ppm =
      fma(p.dscale_ppm_per_year, dt, p.scale_difference_ppm);
  *scale = fma(scale_ppm, kPpmToFactor, 1.0);
  return isfinite(*tx) && isfinite(*ty) && isfinite(*tz) && isfinite(*rx) &&
         isfinite(*ry) && isfinite(*rz) && isfinite(*scale) &&
         fabs(*rx) <= kMaximumSmallAngleRadians &&
         fabs(*ry) <= kMaximumSmallAngleRadians &&
         fabs(*rz) <= kMaximumSmallAngleRadians &&
         *scale >= kMinimumScaleFactor && *scale <= kMaximumScaleFactor;
}

__device__ __forceinline__ bool apply_matrix(
    uint32_t direction, double tx, double ty, double tz, double rx, double ry,
    double rz, double scale, double x, double y, double z, double* out_x,
    double* out_y, double* out_z) {
  if (direction == CUGEO_PROJ_HELMERT_FORWARD_V1) {
    *out_x = fma(scale, fma(ry, z, fma(-rz, y, x)), tx);
    *out_y = fma(scale, fma(-rx, z, fma(rz, x, y)), ty);
    *out_z = fma(scale, fma(rx, y, fma(-ry, x, z)), tz);
  } else {
    // PROJ/EPSG reverse evaluation for the small-angle matrix: remove the
    // translation and scale, then apply the transposed first-order rotation.
    const double ux = (x - tx) / scale;
    const double uy = (y - ty) / scale;
    const double uz = (z - tz) / scale;
    *out_x = fma(-ry, uz, fma(rz, uy, ux));
    *out_y = fma(rx, uz, fma(-rz, ux, uy));
    *out_z = fma(-rx, uy, fma(ry, ux, uz));
  }
  return isfinite(*out_x) && isfinite(*out_y) && isfinite(*out_z);
}

__device__ __forceinline__ bool ecef_to_geodetic(
    double x, double y, double z, double a, double es,
    double* lon_degrees, double* lat_degrees, double* height) {
  // Bowring's closed-form conversion, expressed in normalized coordinates.
  // The selected host PROJ cart stage uses the same published method. Keeping
  // this operation's oracle semantics matters: replacing it with a converged
  // fixed-point solve changes ordinary geographic results by tens of
  // micrometres even though that solve reconstructs ECEF more closely.
  const double reciprocal_a = 1.0 / a;
  const double x_div_a = x * reciprocal_a;
  const double y_div_a = y * reciprocal_a;
  const double z_div_a = z * reciprocal_a;
  const double p_div_a = sqrt(x_div_a * x_div_a + y_div_a * y_div_a);
  if (!isfinite(p_div_a) || !isfinite(z_div_a) ||
      (p_div_a == 0.0 && z_div_a == 0.0)) {
    return false;
  }
  const double b_div_a = sqrt(1.0 - es);
  const double norm = hypot(z_div_a, p_div_a * b_div_a);
  double c = 1.0;
  double s = 0.0;
  if (norm != 0.0) {
    c = p_div_a * b_div_a / norm;
    s = z_div_a / norm;
  }
  const double second_eccentricity_squared = es / (1.0 - es);
  const double y_phi =
      z_div_a + second_eccentricity_squared * b_div_a * s * s * s;
  const double x_phi = p_div_a - es * c * c * c;
  const double norm_phi = hypot(y_phi, x_phi);
  double cos_lat = 1.0;
  double sin_lat = 0.0;
  if (norm_phi != 0.0) {
    cos_lat = x_phi / norm_phi;
    sin_lat = y_phi / norm_phi;
  }
  double lat;
  if (x_phi <= 0.0) {
    lat = copysign(0.5 * kPi, z);
    cos_lat = 0.0;
    sin_lat = copysign(1.0, z);
  } else {
    lat = atan(y_phi / x_phi);
  }
  const double lon = atan2(y_div_a, x_div_a);
  if (cos_lat < 1.0e-6) {
    const double cos_squared = cos_lat * cos_lat;
    const double sin_squared = sin_lat * sin_lat;
    const double b_squared = b_div_a * b_div_a;
    const double radius =
        a * sqrt((cos_squared + b_squared * b_squared * sin_squared) /
                 (cos_squared + b_squared * sin_squared));
    *height = fabs(z) - radius;
  } else {
    const double n = a / sqrt(1.0 - es * sin_lat * sin_lat);
    *height = a * p_div_a / cos_lat - n;
  }

  *lon_degrees = lon * kRadiansToDegrees;
  *lat_degrees = lat * kRadiansToDegrees;
  return isfinite(*lon_degrees) && isfinite(*lat_degrees) &&
         isfinite(*height);
}

template <bool FixedQ62>
__device__ __forceinline__ RowResult transform_row(
    const cugeo_proj_helmert_plan_v1& p, const cugeo_proj_helmert_io_v1& io,
    size_t row, double in_lon, double in_lat, double in_height, double* out_lon,
    double* out_lat, double* out_height, double* out_epoch) {
  if (!geographic_domain(in_lon, in_lat, in_height, p)) {
    return RowResult::kOutOfDomain;
  }
  double epoch, dt;
  if (!epoch_for_row(p, io, row, &epoch, &dt)) {
    return RowResult::kOutOfDomain;
  }

  double source_a, source_es, target_a, target_es;
  if (p.direction == CUGEO_PROJ_HELMERT_FORWARD_V1) {
    source_a = p.source_semi_major_metres;
    source_es = p.source_eccentricity_squared;
    target_a = p.target_semi_major_metres;
    target_es = p.target_eccentricity_squared;
  } else {
    source_a = p.target_semi_major_metres;
    source_es = p.target_eccentricity_squared;
    target_a = p.source_semi_major_metres;
    target_es = p.source_eccentricity_squared;
  }

  double x, y, z;
  if (!geodetic_to_ecef<FixedQ62>(in_lon, in_lat, in_height, source_a,
                                  source_es, &x, &y, &z)) {
    return RowResult::kNumericalFailure;
  }
  double tx, ty, tz, rx, ry, rz, scale;
  if (!effective_parameters(p, dt, &tx, &ty, &tz, &rx, &ry, &rz, &scale)) {
    return RowResult::kOutOfDomain;
  }
  double transformed_x, transformed_y, transformed_z;
  if (!apply_matrix(p.direction, tx, ty, tz, rx, ry, rz, scale, x, y, z,
                    &transformed_x, &transformed_y, &transformed_z) ||
      !ecef_to_geodetic(transformed_x, transformed_y, transformed_z, target_a,
                        target_es, out_lon, out_lat, out_height)) {
    return RowResult::kNumericalFailure;
  }
  if (*out_lon < -180.0 - 128.0 * DBL_EPSILON ||
      *out_lon > 180.0 + 128.0 * DBL_EPSILON ||
      *out_lat < -90.0 - 128.0 * DBL_EPSILON ||
      *out_lat > 90.0 + 128.0 * DBL_EPSILON) {
    return RowResult::kNumericalFailure;
  }
  *out_epoch = epoch;
  return RowResult::kOk;
}

}  // namespace
