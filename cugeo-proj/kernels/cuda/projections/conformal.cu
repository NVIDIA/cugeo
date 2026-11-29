// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native fp64 Lambert Conic Conformal and Polar Stereographic kernels.
//
// The projection formulas are the published definitions (Snyder, Map
// Projections: A Working Manual); no PROJ code is used. Prepared parameters,
// checked conformal inverse, strided buffers, validity, row status, strict
// domain, exact apex/origin, in-place, signed-unit, and caller-stream contracts
// are cugeo-proj's.

#include "../common/runtime.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHalfPi = 0.5 * kPi;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;
constexpr double kPoleInterior =
    1.570796326794896335954210272944995426;  // nextafter(pi/2, 0)
constexpr double kPoleDegreesInterior =
    89.999999999999985789145284797996;  // nextafter(90, 0)
constexpr unsigned kThreads = 256;

// These values are the canonical family-order method IDs. They remain local
// until the shared method enum and dispatch are updated by the integration
// change that makes these kernels reachable through the public ABI.
constexpr uint32_t kMethodLcc = 5;
constexpr uint32_t kMethodPolarStereographic = 9;

// cugeo_proj_cuda_plan::parameters layout version 2 for methods 5 and 9.
// All angles used by the row formulas are radians and all internal projected
// values are metres. Axis and angular-unit normalization are prepared stages.
//
// Common slots:
//   0  a                    semi-major axis, metres
//   1  e                    eccentricity
//   2  es                   eccentricity squared
//   3  lam0                 central meridian, radians
//   4  x0                   false easting, metres
//   5  y0                   false northing, metres
//   6  x_unit_to_metre      signed projected x unit-to-metre factor
//   7  y_unit_to_metre      signed projected y unit-to-metre factor
//  16  forward_lon_min      represented longitude lower bound, degrees
//  17  forward_lon_max      represented longitude upper bound, degrees
//  18  forward_lat_min      latitude lower bound, degrees
//  19  forward_lat_max      latitude upper bound, degrees
//  20  inverse_x_min        projected x lower bound, external signed units
//  21  inverse_x_max        projected x upper bound, external signed units
//  22  inverse_y_min        projected y lower bound, external signed units
//  23  inverse_y_max        projected y upper bound, external signed units
//
// Lambert Conic Conformal family slots:
//   8  n                    cone constant; positive or negative
//   9  F                    cone scale constant; sign agrees with n
//  10  rho0                 normalized origin radius
//  11  k0                   scale (1 for EPSG 9802)
//  12  setup_profile        1 = EPSG 9801 1SP, 2 = EPSG 9802 2SP
//  24-29 gaussian_to_geodetic Poder/Engsager conformal-to-geodetic latitude
//                            coefficients of the ellipsoid
//
// Polar Stereographic family slots:
//   8  akm1                 positive normalized polar scale
//   9  hemisphere_sign      +1 north, -1 south
//  10  setup_profile        1 = EPSG 9810 A, 2 = EPSG 9829 B,
//                            3 = EPSG 9830 C
//
// Profile values describe the operation chosen during setup. The row formulas
// deliberately do not infer a method variant from coincident numeric values.
static_assert(sizeof(((cugeo_proj_cuda_plan*)nullptr)->parameters) /
                      sizeof(double) ==
                  48,
              "conformal launch layout requires 48 fp64 parameter slots");

struct DomainParameters {
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
  double inverse_x_min;
  double inverse_x_max;
  double inverse_y_min;
  double inverse_y_max;
};

struct LccParameters {
  double a;
  double e;
  double es;
  double lam0;
  double x0;
  double y0;
  double x_unit_to_metre;
  double y_unit_to_metre;
  double n;
  double f;
  double rho0;
  double k0;
  double setup_profile;
  DomainParameters domain;
  double gaussian_to_geodetic[6];
};

struct StereographicParameters {
  double a;
  double e;
  double es;
  double lam0;
  double x0;
  double y0;
  double x_unit_to_metre;
  double y_unit_to_metre;
  double akm1;
  double hemisphere_sign;
  double setup_profile;
  DomainParameters domain;
};

// Inverse-only payload for the measured one-warp, all-valid contiguous path.
// Setup-only e/es/profile fields stay in the generic descriptor path and host
// validation. Keeping only values consumed by stereographic_inverse_row also
// avoids passing the complete buffer descriptors to a <=32-row kernel.
struct StereographicInverseParameters {
  double a;
  double lam0;
  double x0;
  double y0;
  double x_unit_to_metre;
  double y_unit_to_metre;
  double akm1;
  double hemisphere_sign;
  DomainParameters domain;
};

enum class RowResult : uint8_t {
  kOk = CUGEO_PROJ_ROW_OK,
  kOutOfDomain = CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
  kOutsideLimits = CUGEO_PROJ_ROW_OUTSIDE_LIMITS,
  kNumericalFailure = CUGEO_PROJ_ROW_NUMERICAL_FAILURE,
};

__host__ inline bool finite(double value) { return std::isfinite(value); }

__host__ inline bool ordered_finite(double lower, double upper) {
  return finite(lower) && finite(upper) && lower <= upper;
}

__host__ bool valid_domain(const DomainParameters& p) {
  return ordered_finite(p.forward_lon_min, p.forward_lon_max) &&
         ordered_finite(p.forward_lat_min, p.forward_lat_max) &&
         p.forward_lat_min >= -90.0 && p.forward_lat_max <= 90.0 &&
         ordered_finite(p.inverse_x_min, p.inverse_x_max) &&
         ordered_finite(p.inverse_y_min, p.inverse_y_max);
}

__host__ bool valid_common(double a, double e, double es, double lam0,
                           double x0, double y0, double x_unit_to_metre,
                           double y_unit_to_metre,
                           const DomainParameters& domain) {
  if (!finite(a) || a <= 0.0 || !finite(e) || e < 0.0 || e >= 1.0 ||
      !finite(es) || es < 0.0 || es >= 1.0 || !finite(lam0) || !finite(x0) ||
      !finite(y0) || !finite(x_unit_to_metre) || x_unit_to_metre == 0.0 ||
      !finite(y_unit_to_metre) || y_unit_to_metre == 0.0 ||
      !valid_domain(domain)) {
    return false;
  }

  const double e_squared = e * e;
  const double scale = fmax(DBL_MIN, fmax(es, e_squared));
  return fabs(es - e_squared) <= 8.0 * DBL_EPSILON * scale;
}

// An ellipsoid's leading coefficient is about twice its third flattening, so
// a block whose coefficients are zero for a non-spherical ellipsoid is
// rejected.
__host__ bool valid_gaussian_to_geodetic(double es, const double (&c)[6]) {
  for (double coefficient : c) {
    if (!finite(coefficient)) return false;
  }
  return es == 0.0 ? c[0] == 0.0 : c[0] > 0.0;
}

__host__ bool valid_parameters(const LccParameters& p) {
  return valid_common(p.a, p.e, p.es, p.lam0, p.x0, p.y0,
                      p.x_unit_to_metre, p.y_unit_to_metre, p.domain) &&
         finite(p.n) && p.n != 0.0 && finite(p.f) && p.f != 0.0 &&
         std::signbit(p.n) == std::signbit(p.f) && finite(p.rho0) &&
         finite(p.k0) && p.k0 > 0.0 &&
         (p.setup_profile == 1.0 || p.setup_profile == 2.0) &&
         valid_gaussian_to_geodetic(p.es, p.gaussian_to_geodetic);
}

__host__ bool valid_parameters(const StereographicParameters& p) {
  return valid_common(p.a, p.e, p.es, p.lam0, p.x0, p.y0,
                      p.x_unit_to_metre, p.y_unit_to_metre, p.domain) &&
         finite(p.akm1) && p.akm1 > 0.0 &&
         (p.hemisphere_sign == 1.0 || p.hemisphere_sign == -1.0) &&
         (p.setup_profile == 1.0 || p.setup_profile == 2.0 ||
          p.setup_profile == 3.0);
}

__device__ __forceinline__ bool geographic_domain(
    double lon, double lat, const DomainParameters& p) {
  return isfinite(lon) && isfinite(lat) && lon >= p.forward_lon_min &&
         lon <= p.forward_lon_max && lat >= p.forward_lat_min &&
         lat <= p.forward_lat_max;
}

__device__ __forceinline__ bool projected_domain(
    double x, double y, const DomainParameters& p) {
  return isfinite(x) && isfinite(y) && x >= p.inverse_x_min &&
         x <= p.inverse_x_max && y >= p.inverse_y_min &&
         y <= p.inverse_y_max;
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

__device__ __forceinline__ double represented_longitude(
    double lam, double lam0, const DomainParameters& p) {
  const double unwrapped = lam + lam0;
  double wrapped = unwrapped - kTwoPi * rint(unwrapped / kTwoPi);
  double lon = wrapped * kRadiansToDegrees;
  if (fabs(fabs(unwrapped) - kPi) <= 4.0 * DBL_EPSILON) {
    lon = copysign(180.0, unwrapped);
  }
  const double midpoint =
      p.forward_lon_min + 0.5 * (p.forward_lon_max - p.forward_lon_min);
  lon += 360.0 * rint((midpoint - lon) / 360.0);
  return lon;
}

__device__ __forceinline__ double snap_geographic_boundary(
    double value, double lower, double upper) {
  const double scale = fmax(1.0, fmax(fabs(lower), fabs(upper)));
  const double tolerance = 64.0 * DBL_EPSILON * scale;
  if (value < lower && lower - value <= tolerance) return lower;
  if (value > upper && value - upper <= tolerance) return upper;
  return value;
}

__device__ __forceinline__ double inverse_spherical_log_t(double log_t) {
  // pi/2 - 2*atan(exp(log_t)), without overflowing either tail.
  if (log_t >= 0.0) {
    return 2.0 * atan(exp(-log_t)) - kHalfPi;
  }
  return kHalfPi - 2.0 * atan(exp(log_t));
}

__device__ __forceinline__ bool conformal_log_t(double phi, double e,
                                                 double* log_t_out) {
  double sin_phi, cos_phi;
  sincos(phi, &sin_phi, &cos_phi);
  const double e_sin = e * sin_phi;
  const double numerator = 1.0 - e_sin;
  const double denominator = 1.0 + e_sin;
  const double half_angle = 0.5 * (kHalfPi - phi);
  if (!(numerator > 0.0) || !(denominator > 0.0) ||
      !(half_angle > 0.0) || !(half_angle < kHalfPi)) {
    return false;
  }
  const double value = log(tan(half_angle)) -
                       0.5 * e * log(numerator / denominator);
  *log_t_out = value;
  return isfinite(value);
}

__device__ __forceinline__ bool conformal_t(double phi, double e,
                                             double* t_out) {
  const double sin_phi = sin(phi);
  const double e_sin = e * sin_phi;
  const double numerator = 1.0 - e_sin;
  const double denominator = 1.0 + e_sin;
  const double half_angle = 0.5 * (kHalfPi - phi);
  if (!(numerator > 0.0) || !(denominator > 0.0) ||
      !(half_angle > 0.0) || !(half_angle < kHalfPi)) {
    return false;
  }
  const double tangent = tan(half_angle);
  const double value =
      e == 0.0
          ? tangent
          : tangent * exp(e * atanh(e_sin));
  *t_out = value;
  return isfinite(value) && value > 0.0;
}

// Poder/Engsager order-six Gaussian-to-geodetic coefficients for the WGS84
// third flattening. Every executable Polar Stereographic profile is fixed to
// WGS84; LCC profiles carry the coefficients of their ellipsoid.
__device__ constexpr double kWgs84GaussianToGeodetic[6] = {
    0x1.b7f32d9314907p-9,  0x1.b907ebfe1e078p-18, 0x1.2f29b4bf3d65ep-26,
    0x1.d9e96dff39f0dp-35, 0x1.8d381b836e954p-43, 0x1.5d1be03c1ebffp-51};

__device__ __forceinline__ double geodetic_from_conformal(
    double chi, const double (&c)[6]) {
  double sin_two_chi;
  double cos_two_chi;
  sincos(2.0 * chi, &sin_two_chi, &cos_two_chi);
  const double two_cos = 2.0 * cos_two_chi;
  double h2 = 0.0;
  double h1 = c[5];
  double h = fma(two_cos, h1, c[4] - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, c[3] - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, c[2] - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, c[1] - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, c[0] - h2);
  return fma(h, sin_two_chi, chi);
}

__device__ __forceinline__ bool normalized_to_external(
    double normalized_x, double normalized_y, double a, double x0, double y0,
    double x_unit_to_metre, double y_unit_to_metre, double* out_x,
    double* out_y) {
  const double x_metres = fma(a, normalized_x, x0);
  const double y_metres = fma(a, normalized_y, y0);
  const double x = x_metres / x_unit_to_metre;
  const double y = y_metres / y_unit_to_metre;
  if (!isfinite(x) || !isfinite(y)) return false;
  *out_x = x;
  *out_y = y;
  return true;
}

__device__ __forceinline__ bool external_to_normalized(
    double x, double y, double a, double x0, double y0,
    double x_unit_to_metre, double y_unit_to_metre, double* normalized_x,
    double* normalized_y) {
  const double x_metres = x * x_unit_to_metre;
  const double y_metres = y * y_unit_to_metre;
  const double nx = (x_metres - x0) / a;
  const double ny = (y_metres - y0) / a;
  if (!isfinite(nx) || !isfinite(ny)) return false;
  *normalized_x = nx;
  *normalized_y = ny;
  return true;
}

__device__ __forceinline__ bool reconstructed_origin_radius(
    double radius, double normalized_setup_scale, double a, double x0,
    double y0) {
  if (radius == 0.0) return true;
  // A mathematically exact origin/apex can reconstruct a few ulps away from
  // zero after its rounded projected coordinate passes through signed units,
  // false offsets, and division by a. Bound that representation band by the
  // involved normalized magnitudes and cap the physical snap at 0.25 um.
  const double magnitude =
      1.0 + fabs(normalized_setup_scale) + fabs(x0 / a) + fabs(y0 / a);
  const double representation_band = 32.0 * DBL_EPSILON * magnitude;
  const double contract_band = 0.25e-6 / a;
  return radius <= fmin(representation_band, contract_band);
}

__device__ __forceinline__ RowResult lcc_forward_row(
    double lon, double lat, const LccParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p.domain)) {
    return static_cast<RowResult>(cugeo_proj_geographic_bound_status(lon, lat));
  }

  const double cone_sign = copysign(1.0, p.n);
  const double signed_lat = cone_sign * lat;
  if (signed_lat <= -kPoleDegreesInterior) return RowResult::kOutOfDomain;

  double rho;
  if (signed_lat >= kPoleDegreesInterior) {
    rho = copysign(0.0, p.n);
  } else {
    const double phi = lat * kDegreesToRadians;
    double log_t;
    if (!conformal_log_t(phi, p.e, &log_t)) {
      return RowResult::kNumericalFailure;
    }
    rho = p.f * p.k0 * exp(p.n * log_t);
  }

  const double lam = normalized_delta_longitude(lon, p.lam0);
  const double theta = p.n * lam;
  double sin_theta, cos_theta;
  sincos(theta, &sin_theta, &cos_theta);
  const double nx = rho * sin_theta;
  const double ny = fma(-rho, cos_theta, p.rho0);
  if (!isfinite(rho) || !isfinite(nx) || !isfinite(ny) ||
      !normalized_to_external(nx, ny, p.a, p.x0, p.y0,
                              p.x_unit_to_metre, p.y_unit_to_metre, out_x,
                              out_y)) {
    return RowResult::kNumericalFailure;
  }
  return RowResult::kOk;
}

__device__ __forceinline__ RowResult lcc_inverse_row(
    double x, double y, const LccParameters& p, double* out_lon,
    double* out_lat) {
  if (!projected_domain(x, y, p.domain)) return RowResult::kOutsideLimits;

  double nx, ny;
  if (!external_to_normalized(x, y, p.a, p.x0, p.y0,
                              p.x_unit_to_metre, p.y_unit_to_metre, &nx,
                              &ny)) {
    return RowResult::kNumericalFailure;
  }
  double dy = p.rho0 - ny;
  const double rho_magnitude = hypot(nx, dy);
  if (!isfinite(rho_magnitude)) return RowResult::kNumericalFailure;

  double lam;
  double phi;
  if (reconstructed_origin_radius(rho_magnitude, p.rho0, p.a, p.x0,
                                  p.y0)) {
    // Canonical apex: signed zero must not affect longitude selection.
    lam = 0.0;
    phi = copysign(kHalfPi, p.n);
  } else {
    double rho = rho_magnitude;
    if (p.n < 0.0) {
      rho = -rho;
      nx = -nx;
      dy = -dy;
    }
    const double ratio = rho / (p.f * p.k0);
    if (!(ratio > 0.0) || !isfinite(ratio)) {
      return RowResult::kNumericalFailure;
    }
    lam = atan2(nx, dy) / p.n;
    const double log_t = log(ratio) / p.n;
    const double chi = inverse_spherical_log_t(log_t);
    phi = geodetic_from_conformal(chi, p.gaussian_to_geodetic);
    if (!isfinite(lam) || !isfinite(log_t) || !isfinite(phi)) {
      return RowResult::kNumericalFailure;
    }
  }

  const double lon = snap_geographic_boundary(
      represented_longitude(lam, p.lam0, p.domain),
      p.domain.forward_lon_min, p.domain.forward_lon_max);
  const double lat = snap_geographic_boundary(
      phi * kRadiansToDegrees, p.domain.forward_lat_min,
      p.domain.forward_lat_max);
  if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
  if (!geographic_domain(lon, lat, p.domain)) {
    return RowResult::kOutsideLimits;
  }
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

__device__ __forceinline__ RowResult stereographic_forward_row(
    double lon, double lat, const StereographicParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p.domain)) {
    return static_cast<RowResult>(cugeo_proj_geographic_bound_status(lon, lat));
  }

  // The opposite pole: cugeo-proj's guard, not established as PROJ's
  // rejection.
  const double signed_lat = p.hemisphere_sign * lat;
  if (signed_lat <= -kPoleDegreesInterior) {
    return RowResult::kOutsideLimits;
  }

  double rho;
  if (signed_lat >= kPoleDegreesInterior) {
    rho = 0.0;
  } else {
    const double phi = lat * kDegreesToRadians;
    double t;
    if (!conformal_t(p.hemisphere_sign * phi, p.e, &t)) {
      return RowResult::kNumericalFailure;
    }
    rho = p.akm1 * t;
  }

  const double lam = normalized_delta_longitude(lon, p.lam0);
  double sin_lam, cos_lam;
  sincos(lam, &sin_lam, &cos_lam);
  const double nx = rho * sin_lam;
  const double ny = -p.hemisphere_sign * rho * cos_lam;
  if (!isfinite(rho) || !isfinite(nx) || !isfinite(ny) ||
      !normalized_to_external(nx, ny, p.a, p.x0, p.y0,
                              p.x_unit_to_metre, p.y_unit_to_metre, out_x,
                              out_y)) {
    return RowResult::kNumericalFailure;
  }
  return RowResult::kOk;
}

template <typename Parameters>
__device__ __forceinline__ RowResult stereographic_inverse_row(
    double x, double y, const Parameters& p, double* out_lon,
    double* out_lat) {
  if (!projected_domain(x, y, p.domain)) return RowResult::kOutsideLimits;

  double nx, ny;
  if (!external_to_normalized(x, y, p.a, p.x0, p.y0,
                              p.x_unit_to_metre, p.y_unit_to_metre, &nx,
                              &ny)) {
    return RowResult::kNumericalFailure;
  }
  const double y_adjusted = -p.hemisphere_sign * ny;
  const double rho = hypot(nx, y_adjusted);
  if (!isfinite(rho)) return RowResult::kNumericalFailure;

  double lam;
  double phi;
  if (reconstructed_origin_radius(rho, 0.0, p.a, p.x0, p.y0)) {
    // Fix the upstream signed-zero atan2 bug: every exact false origin maps to
    // the selected central meridian and pole for variants A, B, and C.
    lam = 0.0;
    phi = p.hemisphere_sign * kHalfPi;
  } else {
    const double t = rho / p.akm1;
    if (!(t > 0.0) || !isfinite(t)) {
      return RowResult::kNumericalFailure;
    }
    lam = atan2(nx, y_adjusted);
    const double chi = kHalfPi - 2.0 * atan(t);
    const double adjusted_phi =
        geodetic_from_conformal(chi, kWgs84GaussianToGeodetic);
    if (!isfinite(adjusted_phi)) return RowResult::kNumericalFailure;
    phi = p.hemisphere_sign * adjusted_phi;
  }

  const double lon = snap_geographic_boundary(
      represented_longitude(lam, p.lam0, p.domain),
      p.domain.forward_lon_min, p.domain.forward_lon_max);
  const double lat = snap_geographic_boundary(
      phi * kRadiansToDegrees, p.domain.forward_lat_min,
      p.domain.forward_lat_max);
  if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
  if (!geographic_domain(lon, lat, p.domain)) {
    return RowResult::kOutsideLimits;
  }
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

__global__ __launch_bounds__(32, 1) void
stereographic_inverse_small_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count,
    StereographicInverseParameters parameters) {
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
  } else {
    status = static_cast<uint8_t>(stereographic_inverse_row(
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

template <uint32_t Method, uint32_t Direction, typename Parameters>
__global__ __launch_bounds__(kThreads) void conformal_kernel(
    cugeo_proj_device_io io, Parameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;

  // Both inputs are loaded before either output write, preserving exact
  // in-place execution. Partial overlap is rejected by ABI validation.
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
    if constexpr (Method == kMethodLcc) {
      if constexpr (Direction == 1) {
        result = lcc_forward_row(first, second, parameters, &out_first,
                                 &out_second);
      } else {
        result = lcc_inverse_row(first, second, parameters, &out_first,
                                 &out_second);
      }
    } else {
      if constexpr (Direction == 1) {
        result = stereographic_forward_row(first, second, parameters,
                                           &out_first, &out_second);
      } else {
        result = stereographic_inverse_row(first, second, parameters,
                                           &out_first, &out_second);
      }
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

template <uint32_t Method, uint32_t Direction, typename Parameters>
cudaError_t launch_projection(cugeo_proj_device_io io,
                              const Parameters& parameters,
                              unsigned blocks, cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  conformal_kernel<Method, Direction>
      <<<blocks, kThreads, 0, stream>>>(io, parameters);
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

cudaError_t launch_small_stereographic_inverse(
    cugeo_proj_device_io io, const StereographicParameters& p,
    cudaStream_t stream) {
  const auto* x = reinterpret_cast<const double*>(
      static_cast<const char*>(io.x.data) + io.x.offset_bytes);
  const auto* y = reinterpret_cast<const double*>(
      static_cast<const char*>(io.y.data) + io.y.offset_bytes);
  auto* out_x = reinterpret_cast<double*>(
      static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
  auto* out_y = reinterpret_cast<double*>(
      static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
  auto* status = io.status.data + io.status.offset_bytes;
  const StereographicInverseParameters compact{
      p.a,
      p.lam0,
      p.x0,
      p.y0,
      p.x_unit_to_metre,
      p.y_unit_to_metre,
      p.akm1,
      p.hemisphere_sign,
      p.domain,
  };
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  stereographic_inverse_small_contiguous_kernel<<<1, 32, 0, stream>>>(
      x, y, out_x, out_y, status, io.x.count, compact);
  return cugeo_proj_cuda_launch_result();
}

cudaError_t launch_selected(cugeo_proj_device_io io, const LccParameters& lcc,
                            const StereographicParameters& stereographic,
                            uint32_t method, uint32_t direction,
                            unsigned blocks, cudaStream_t stream) {
  if (direction == 1) {
    if (method == kMethodLcc) {
      return launch_projection<kMethodLcc, 1>(io, lcc, blocks, stream);
    }
    if (method == kMethodPolarStereographic) {
      return launch_projection<kMethodPolarStereographic, 1>(
          io, stereographic, blocks, stream);
    }
    return cudaErrorInvalidValue;
  }

  if (method == kMethodLcc) {
    return launch_projection<kMethodLcc, 2>(io, lcc, blocks, stream);
  }
  if (method == kMethodPolarStereographic) {
    if (small_all_valid_contiguous(io)) {
      return launch_small_stereographic_inverse(io, stereographic, stream);
    }
    return launch_projection<kMethodPolarStereographic, 2>(
        io, stereographic, blocks, stream);
  }
  return cudaErrorInvalidValue;
}

DomainParameters load_domain(const double* values) {
  return DomainParameters{
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_FORWARD_LONGITUDE_MIN_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_FORWARD_LONGITUDE_MAX_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_FORWARD_LATITUDE_MIN_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_FORWARD_LATITUDE_MAX_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_INVERSE_X_MIN],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_INVERSE_X_MAX],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_INVERSE_Y_MIN],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_INVERSE_Y_MAX]};
}

LccParameters load_lcc(const double* values) {
  return LccParameters{
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_SEMI_MAJOR_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_ECCENTRICITY],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_ECCENTRICITY_SQUARED],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_CENTRAL_MERIDIAN_RADIANS],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_FALSE_EASTING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_FALSE_NORTHING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_X_UNIT_TO_METRE],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_Y_UNIT_TO_METRE],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_CONE_CONSTANT],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_CONE_SCALE_CONSTANT],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_NORMALIZED_ORIGIN_RADIUS],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_SCALE_FACTOR],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_SETUP_PROFILE],
      load_domain(values),
      {values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_GAUSSIAN_TO_GEODETIC_0],
       values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_GAUSSIAN_TO_GEODETIC_1],
       values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_GAUSSIAN_TO_GEODETIC_2],
       values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_GAUSSIAN_TO_GEODETIC_3],
       values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_GAUSSIAN_TO_GEODETIC_4],
       values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_LCC_GAUSSIAN_TO_GEODETIC_5]},
  };
}

StereographicParameters load_stereographic(const double* values) {
  return StereographicParameters{
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_SEMI_MAJOR_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_ECCENTRICITY],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_ECCENTRICITY_SQUARED],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_CENTRAL_MERIDIAN_RADIANS],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_FALSE_EASTING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_FALSE_NORTHING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_X_UNIT_TO_METRE],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_Y_UNIT_TO_METRE],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_NORMALIZED_POLAR_SCALE],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_HEMISPHERE_SIGN],
      values[CUGEO_PROJ_CUDA_SLOT_CONFORMAL_POLAR_SETUP_PROFILE],
      load_domain(values),
  };
}

}  // namespace

// Accepts a plan whose header and parameters the conformal launch can run;
// returns cudaErrorInvalidValue otherwise.
extern "C" cudaError_t cugeo_proj_validate_conformal(const cugeo_proj_cuda_plan* plan) {
  if (plan == nullptr || plan->argument_layout_version != CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION ||
      (plan->direction != 1 && plan->direction != 2) ||
      (plan->method != kMethodLcc &&
       plan->method != kMethodPolarStereographic)) {
    return cudaErrorInvalidValue;
  }

  if ((plan->method == kMethodLcc && !valid_parameters(load_lcc(plan->parameters))) ||
      (plan->method == kMethodPolarStereographic &&
       !valid_parameters(load_stereographic(plan->parameters)))) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

extern "C" cudaError_t cugeo_proj_launch_conformal(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream) {
  const LccParameters lcc = load_lcc(plan->parameters);
  const StereographicParameters stereographic =
      load_stereographic(plan->parameters);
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
    const size_t last_byte = end_bit / 8 + (end_bit % 8 != 0);
    const size_t byte_count = last_byte - first_byte;
    const size_t validity_block_count =
        byte_count / kThreads + (byte_count % kThreads != 0);
    if (validity_block_count >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
      return cudaErrorInvalidConfiguration;
    }
    validity_blocks = static_cast<unsigned>(validity_block_count);
  }

  cudaError_t result = launch_selected(io, lcc, stereographic, plan->method,
                                       plan->direction, blocks, stream);
  if (result != cudaSuccess) return result;

  if (io.has_output_validity) {
    CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
    cugeo_proj_validity_kernel<<<validity_blocks, kThreads, 0, stream>>>(io);
    result = cugeo_proj_cuda_launch_result();
  }
  return result;
}
