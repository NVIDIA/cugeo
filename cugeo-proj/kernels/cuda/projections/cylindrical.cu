// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native fp64 Web Mercator, Mercator, and Equidistant Cylindrical kernels.
//
// The projection formulas are the published definitions (Snyder, Map
// Projections: A Working Manual, and the EPSG:1028 Equidistant Cylindrical
// method); no PROJ code is used. Prepared parameters, strided buffers, validity,
// row-status, domain, in-place, and caller-stream contracts are cugeo-proj's.

#include "../common/runtime.cuh"
#include "../common/qualification_telemetry.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kPiOuter = 3.141592653589793560087173318606801331;
constexpr double kHalfPi = 0.5 * kPi;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;
#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
constexpr uint32_t kTelemetryEqcMeridionalInverse = 18;
#endif
constexpr unsigned kThreads = 256;

// Seventh-order WGS84 meridional-arc coefficients. The normalized arc is
// c0*phi + sum(cj*sin(2*j*phi), j=1..7). This retains sub-micrometre error
// against an independently evaluated ellipsoidal meridian over both poles.
__device__ __constant__ double kWgs84MeridionalCoefficients[8] = {
    0x1.ff245cc920f5cp-1,  -0x1.4998369e5ea7ep-9,
    0x1.62372c42e2cf8p-19, -0x1.d9bad35e2cd6bp-29,
    0x1.57a7902f85128p-38,  -0x1.04014da279037p-47,
    0x1.938851f747f8ep-57, -0x1.37cfdf12630f3p-66,
};

// Exact values produced by lowering the registered EPSG:3994 operation. Keep
// these as binary64 hexadecimal literals so exact-profile dispatch cannot
// silently broaden when host-side setup arithmetic changes.
constexpr double kMercatorBScale = 0x1.2639bc0ff65c1p+22;
constexpr double kMercatorBEccentricity = 0x1.4f21a3cdaaf9ap-4;
constexpr double kMercatorBCentralMeridian = 0x1.becde5da115a9p+0;

// cugeo_proj_cuda_plan::parameters layout version 2 for methods 2, 3, and 4:
//
//   0  a                         semi-major axis, metres
//   1  e                         eccentricity (not eccentricity squared)
//   2  k0                        longitude scale for Mercator and EQC
//   3  lam0                      central meridian, radians
//   4  x0                        false easting, metres
//   5  y0                        false northing, metres
//   6  cos_lat_ts                cos(standard parallel), EQC only
//   7  forward_lon_min           input longitude lower bound, degrees
//   8  forward_lon_max           input longitude upper bound, degrees
//   9  forward_lat_min           input latitude lower bound, degrees
//  10  forward_lat_max           input latitude upper bound, degrees
//  11  inverse_x_min             input easting lower bound, metres
//  12  inverse_x_max             input easting upper bound, metres
//  13  inverse_y_min             input northing lower bound, metres
//  14  inverse_y_max             input northing upper bound, metres
//  15  inverse_a                 reciprocal semi-major axis
//  16  inverse_k0                reciprocal longitude scale
//
// Axis and unit normalization are separate prepared stages. Consequently this
// kernel always consumes/produces longitude-latitude degrees on the geographic
// side and easting-northing metres on the projected side.
struct CylindricalParameters {
  double a;
  double e;
  double k0;
  double lam0;
  double x0;
  double y0;
  double cos_lat_ts;
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
  double inverse_x_min;
  double inverse_x_max;
  double inverse_y_min;
  double inverse_y_max;
  double inverse_a;
  double inverse_k0;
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

__host__ bool valid_parameters(const CylindricalParameters& p,
                               uint32_t method) {
  if (!finite(p.a) || p.a <= 0.0 || !finite(p.lam0) || !finite(p.x0) ||
      !finite(p.y0) ||
      !ordered_finite(p.forward_lon_min, p.forward_lon_max) ||
      !ordered_finite(p.forward_lat_min, p.forward_lat_max) ||
      !ordered_finite(p.inverse_x_min, p.inverse_x_max) ||
      !ordered_finite(p.inverse_y_min, p.inverse_y_max) ||
      !finite(p.inverse_a) || p.inverse_a <= 0.0 ||
      !finite(p.inverse_k0) || p.inverse_k0 <= 0.0) {
    return false;
  }

  if (method == CUGEO_PROJ_CUDA_MERCATOR) {
    return finite(p.e) && p.e >= 0.0 && p.e < 1.0 && finite(p.k0) &&
           p.k0 > 0.0;
  }
  if (method == CUGEO_PROJ_CUDA_EQUIDISTANT_CYLINDRICAL) {
    return finite(p.e) && p.e > 0.0 && p.e < 1.0 && finite(p.k0) &&
           p.k0 > 0.0 && finite(p.cos_lat_ts) && p.cos_lat_ts > 0.0 &&
           finite(p.inverse_k0) && p.inverse_k0 > 0.0;
  }
  return method == CUGEO_PROJ_CUDA_WEB_MERCATOR;
}

__device__ __forceinline__ bool geographic_domain(
    double lon, double lat, const CylindricalParameters& p) {
  return isfinite(lon) && isfinite(lat) && lon >= p.forward_lon_min &&
         lon <= p.forward_lon_max && lat >= p.forward_lat_min &&
         lat <= p.forward_lat_max;
}

__device__ __forceinline__ bool projected_domain(
    double x, double y, const CylindricalParameters& p) {
  return isfinite(x) && isfinite(y) && x >= p.inverse_x_min &&
         x <= p.inverse_x_max && y >= p.inverse_y_min &&
         y <= p.inverse_y_max;
}

__device__ __forceinline__ double normalized_delta_longitude(double lon,
                                                               double lam0) {
  double delta = lon * kDegreesToRadians - lam0;
  // This function is called only after the registered domain check. Profiles
  // with a +/-540-degree representation have a zero central meridian; the
  // narrower profiles remain within one turn of their selected meridian.
  // Therefore delta is in [-3pi, 3pi] and at most two adjustments suffice.
  // The second positive-side adjustment preserves PROJ's cut convention:
  // +180 degrees remains +pi, while the equivalent outer +540 maps to -pi.
  if (delta < -kPi) {
    delta += kTwoPi;
  } else if (delta > kPi) {
    delta -= kTwoPi;
    if (delta >= kPi) delta -= kTwoPi;
  }
  return delta;
}

template <uint32_t Method>
__device__ __forceinline__ double represented_longitude(
    double lam, const CylindricalParameters& p) {
  const double unwrapped = lam + p.lam0;
  if constexpr (Method == CUGEO_PROJ_CUDA_WEB_MERCATOR) {
    if (unwrapped <= kPiOuter && unwrapped >= -kPiOuter) {
      return unwrapped * kRadiansToDegrees;
    }
  } else {
    double lon = unwrapped * kRadiansToDegrees;
    if (lon > 180.0) {
      lon -= 360.0;
    } else if (lon < -180.0) {
      lon += 360.0;
    }
    return lon;
  }

  double wrapped = lam + p.lam0;
  wrapped -= kTwoPi * rint(wrapped / kTwoPi);
  double lon = wrapped * kRadiansToDegrees;
  // Preserve the selected side of the antimeridian. CUDA's rint reduction can
  // otherwise map -pi to +pi and +pi to -pi while both are physically equal.
  if (fabs(fabs(unwrapped) - kPi) <= 4.0 * DBL_EPSILON) {
    lon = copysign(180.0, unwrapped);
  }

  // Select the equivalent longitude nearest the prepared representation's
  // midpoint. This preserves canonical [-180, 180] output while also making
  // explicitly selected [0, 360] and antimeridian-crossing profiles usable.
  const double midpoint =
      p.forward_lon_min + 0.5 * (p.forward_lon_max - p.forward_lon_min);
  lon += 360.0 * rint((midpoint - lon) / 360.0);
  return lon;
}

__device__ __forceinline__ double snap_geographic_boundary(
    double value, double lower, double upper) {
  if (value >= lower && value <= upper) return value;
  const double scale = fmax(1.0, fmax(fabs(lower), fabs(upper)));
  const double tolerance = 64.0 * DBL_EPSILON * scale;
  if (value < lower && lower - value <= tolerance) return lower;
  if (value > upper && value - upper <= tolerance) return upper;
  return value;
}

__device__ __forceinline__ double snap_projected_boundary(
    double value, double lower, double upper) {
  if (value >= lower && value <= upper) return value;
  const double scale = fmax(1.0, fmax(fabs(lower), fabs(upper)));
  const double tolerance = 8.0 * DBL_EPSILON * scale;
  if (value < lower && lower - value <= tolerance) return lower;
  if (value > upper && value - upper <= tolerance) return upper;
  return value;
}

__device__ __forceinline__ double inverse_isometric_latitude(double psi) {
  return 2.0 * atan(exp(psi)) - kHalfPi;
}

__device__ __forceinline__ double spherical_isometric_latitude(double phi) {
  // This symmetric form is well-conditioned around zero and is the form used
  // by the ellipsoidal Mercator correction below.
  return asinh(tan(phi));
}

__device__ __forceinline__ double web_isometric_latitude(double phi) {
  // Use the conventional log/tan Web Mercator path with odd symmetry.
  // The prepared EPSG:3857 inverse rectangle is symmetric, so this also keeps
  // both exact forward latitude boundaries inside that same rectangle.
  if (phi == 0.0) return phi;
  const double magnitude = log(tan(0.25 * kPi + 0.5 * fabs(phi)));
  return copysign(magnitude, phi);
}

__device__ __forceinline__ double mercator_isometric_latitude(double phi,
                                                               double e) {
  const double spherical = spherical_isometric_latitude(phi);
  if (e == 0.0) return spherical;
  return spherical - e * atanh(e * sin(phi));
}

__device__ __forceinline__ double wgs84_geodetic_from_conformal(double chi) {
  // Poder/Engsager order-six Gaussian-to-geodetic coefficients for the WGS84
  // third flattening. Every registered Mercator profile is fixed to WGS84.
  constexpr double c0 = 0x1.b7f32d9314907p-9;
  constexpr double c1 = 0x1.b907ebfe1e078p-18;
  constexpr double c2 = 0x1.2f29b4bf3d65ep-26;
  constexpr double c3 = 0x1.d9e96dff39f0dp-35;
  constexpr double c4 = 0x1.8d381b836e954p-43;
  constexpr double c5 = 0x1.5d1be03c1ebffp-51;
  double sin_two_chi;
  double cos_two_chi;
  sincos(2.0 * chi, &sin_two_chi, &cos_two_chi);
  const double two_cos = 2.0 * cos_two_chi;
  double h2 = 0.0;
  double h1 = c5;
  double h = fma(two_cos, h1, c4 - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, c3 - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, c2 - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, c1 - h2);
  h2 = h1;
  h1 = h;
  h = fma(two_cos, h1, c0 - h2);
  return fma(h, sin_two_chi, chi);
}

__device__ __forceinline__ bool inverse_ellipsoidal_mercator(
    double psi, double e, double* phi_out) {
  if (e == 0.0) {
    *phi_out = inverse_isometric_latitude(psi);
    return isfinite(*phi_out);
  }
  const double chi = inverse_isometric_latitude(psi);
  *phi_out = wgs84_geodetic_from_conformal(chi);
  return isfinite(*phi_out);
}

__device__ __forceinline__ double wgs84_meridional_arc(double phi,
                                                        double* derivative) {
  double sin_two;
  double cos_two;
  sincos(2.0 * phi, &sin_two, &cos_two);
  double arc = kWgs84MeridionalCoefficients[0] * phi;
  double arc_derivative = kWgs84MeridionalCoefficients[0];
  double previous_sin = 0.0;
  double current_sin = sin_two;
  double previous_cos = 1.0;
  double current_cos = cos_two;
  const double two_cos = 2.0 * cos_two;
#pragma unroll
  for (int harmonic = 1; harmonic <= 7; ++harmonic) {
    const double coefficient = kWgs84MeridionalCoefficients[harmonic];
    arc = fma(coefficient, current_sin, arc);
    arc_derivative =
        fma((2.0 * harmonic) * coefficient, current_cos, arc_derivative);
    const double next_sin = fma(two_cos, current_sin, -previous_sin);
    const double next_cos = fma(two_cos, current_cos, -previous_cos);
    previous_sin = current_sin;
    current_sin = next_sin;
    previous_cos = current_cos;
    current_cos = next_cos;
  }
  if (derivative != nullptr) *derivative = arc_derivative;
  return arc;
}

__device__ __forceinline__ bool inverse_wgs84_meridional_arc(
    double target, double* phi_out) {
  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  double lower = -kHalfPi;
  double upper = kHalfPi;
  double phi = fmin(fmax(target / kWgs84MeridionalCoefficients[0], lower),
                    upper);
  const double tolerance = 2.0 * DBL_EPSILON * (1.0 + fabs(target));
#pragma unroll 1
  for (int iteration = 0; iteration < 8; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
        kTelemetryEqcMeridionalInverse, iteration);
    double derivative;
    const double residual =
        wgs84_meridional_arc(phi, &derivative) - target;
    if (!isfinite(residual) || !isfinite(derivative) || derivative <= 0.0) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryEqcMeridionalInverse, false, false);
    }
    if (fabs(residual) <= tolerance) {
      *phi_out = phi;
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryEqcMeridionalInverse, true, false);
    }
    if (residual < 0.0)
      lower = phi;
    else
      upper = phi;
    const double candidate = phi - residual / derivative;
    phi = isfinite(candidate) && candidate > lower && candidate < upper
              ? candidate
              : lower + 0.5 * (upper - lower);
  }
  const double residual = wgs84_meridional_arc(phi, nullptr) - target;
  *phi_out = phi;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryEqcMeridionalInverse,
      isfinite(phi) && isfinite(residual) && fabs(residual) <= tolerance,
      false);
}

template <uint32_t Method>
__device__ __forceinline__ RowResult forward_row(
    double lon, double lat, const CylindricalParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p)) return static_cast<RowResult>(
        cugeo_proj_geographic_bound_status(lon, lat));

  const double lam = normalized_delta_longitude(lon, p.lam0);
  const double phi = lat * kDegreesToRadians;
  double x;
  double y;
  if constexpr (Method == CUGEO_PROJ_CUDA_WEB_MERCATOR) {
    x = fma(p.a, lam, p.x0);
    y = fma(p.a, web_isometric_latitude(phi), p.y0);
  } else if constexpr (Method == CUGEO_PROJ_CUDA_MERCATOR) {
    x = fma(p.a * p.k0, lam, p.x0);
    y = fma(p.a * p.k0, mercator_isometric_latitude(phi, p.e), p.y0);
  } else {
    x = fma(p.a * p.k0, lam, p.x0);
    y = fma(p.a, wgs84_meridional_arc(phi, nullptr), p.y0);
    x = snap_projected_boundary(x, p.inverse_x_min, p.inverse_x_max);
    y = snap_projected_boundary(y, p.inverse_y_min, p.inverse_y_max);
  }

  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

template <uint32_t Method>
__device__ __forceinline__ RowResult inverse_row(
    double x, double y, const CylindricalParameters& p, double* out_lon,
    double* out_lat) {
  if (!projected_domain(x, y, p)) return RowResult::kOutsideLimits;

  const double normalized_x = (x - p.x0) * p.inverse_a;
  const double normalized_y = (y - p.y0) * p.inverse_a;
  double lam;
  double phi;
  if constexpr (Method == CUGEO_PROJ_CUDA_WEB_MERCATOR) {
    lam = normalized_x;
    phi = inverse_isometric_latitude(normalized_y);
  } else if constexpr (Method == CUGEO_PROJ_CUDA_MERCATOR) {
    lam = normalized_x * p.inverse_k0;
    if (!inverse_ellipsoidal_mercator(normalized_y * p.inverse_k0, p.e,
                                      &phi)) {
      return RowResult::kNumericalFailure;
    }
  } else {
    lam = normalized_x * p.inverse_k0;
    if (!inverse_wgs84_meridional_arc(normalized_y, &phi)) {
      return RowResult::kNumericalFailure;
    }
  }

  const double lon = snap_geographic_boundary(
      represented_longitude<Method>(lam, p), p.forward_lon_min,
      p.forward_lon_max);
  const double lat = snap_geographic_boundary(
      phi * kRadiansToDegrees, p.forward_lat_min, p.forward_lat_max);
  if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
  if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

template <uint32_t Method, uint32_t Direction>
__global__ __launch_bounds__(kThreads) void cylindrical_kernel(
    cugeo_proj_device_io io, CylindricalParameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;

  // Load both inputs before either output write so exact in-place x/y layouts
  // are safe. Partial overlap is rejected by the ABI validation layer.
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
    if constexpr (Direction == 1) {
      result = forward_row<Method>(first, second, parameters, &out_first,
                                   &out_second);
    } else {
      result = inverse_row<Method>(first, second, parameters, &out_first,
                                   &out_second);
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

template <uint32_t Method, uint32_t Direction>
__global__ __launch_bounds__(kThreads) void cylindrical_contiguous_kernel(
    const double* input_x, const double* input_y, double* output_x,
    double* output_y, uint8_t* statuses, size_t count,
    CylindricalParameters parameters) {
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
    if constexpr (Direction == 1) {
      result = forward_row<Method>(first, second, parameters, &out_first,
                                   &out_second);
    } else {
      result = inverse_row<Method>(first, second, parameters, &out_first,
                                   &out_second);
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

__device__ __forceinline__ RowResult mercator_b_forward_exact_row(
    double lon, double lat, double* out_x, double* out_y) {
  if (lon < -180.0 || lon > 180.0 || lat < -89.0 || lat > 89.0) {
    return static_cast<RowResult>(cugeo_proj_geographic_bound_status(lon, lat));
  }
  double lam = lon * kDegreesToRadians - kMercatorBCentralMeridian;
  if (lam < -kPi) lam += kTwoPi;
  const double phi = lat * kDegreesToRadians;
  const double x = fma(kMercatorBScale, lam, 0.0);
  const double y = fma(kMercatorBScale,
                       mercator_isometric_latitude(phi, kMercatorBEccentricity),
                       0.0);
  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

__global__ __launch_bounds__(kThreads) void mercator_b_forward_exact_contiguous_kernel(
    const double* input_x, const double* input_y, double* output_x,
    double* output_y, uint8_t* statuses, size_t count) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;

  // Preserve exact in-place execution by loading both ordinates first.
  const double lon = input_x[row];
  const double lat = input_y[row];
  double x = NAN;
  double y = NAN;
  uint8_t status;
  if (!isfinite(lon) || !isfinite(lat)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    status = static_cast<uint8_t>(
        mercator_b_forward_exact_row(lon, lat, &x, &y));
  }
  output_x[row] = x;
  output_y[row] = y;
  statuses[row] = status;
}

__global__ __launch_bounds__(kThreads) void mercator_b_forward_exact_descriptor_kernel(
    cugeo_proj_device_io io) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;
  const double lon = cugeo_proj_load64(io.x, row);
  const double lat = cugeo_proj_load64(io.y, row);
  double x = NAN;
  double y = NAN;
  uint8_t status;
  if (!cugeo_proj_valid_at(io.has_input_validity ? &io.input_validity : nullptr,
                        row)) {
    status = CUGEO_PROJ_ROW_NULL_INPUT;
  } else if (!isfinite(lon) || !isfinite(lat)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    status = static_cast<uint8_t>(
        mercator_b_forward_exact_row(lon, lat, &x, &y));
  }
  if (status != CUGEO_PROJ_ROW_OK) x = y = NAN;
  cugeo_proj_store64(io.out_x, row, x);
  cugeo_proj_store64(io.out_y, row, y);
  cugeo_proj_status_at(io.status, row, status);
}

cudaError_t launch_mercator_b_forward_exact(cugeo_proj_device_io io,
                                             unsigned blocks,
                                             cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (!contiguous_without_validity(io)) {
    mercator_b_forward_exact_descriptor_kernel<<<blocks, kThreads, 0, stream>>>(io);
    return cugeo_proj_cuda_launch_result();
  }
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
  mercator_b_forward_exact_contiguous_kernel<<<blocks, kThreads, 0, stream>>>(
      input_x, input_y, output_x, output_y, statuses, io.x.count);
  return cugeo_proj_cuda_launch_result();
}

template <uint32_t Method, uint32_t Direction>
cudaError_t launch_projection(cugeo_proj_device_io io,
                              const CylindricalParameters& parameters,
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
    cylindrical_contiguous_kernel<Method, Direction>
        <<<blocks, kThreads, 0, stream>>>(input_x, input_y, output_x, output_y,
                                         statuses, io.x.count, parameters);
  } else {
    cylindrical_kernel<Method, Direction>
        <<<blocks, kThreads, 0, stream>>>(io, parameters);
  }
  return cugeo_proj_cuda_launch_result();
}

cudaError_t launch_selected(cugeo_proj_device_io io,
                            const CylindricalParameters& parameters,
                            uint32_t method, uint32_t direction,
                            unsigned blocks, cudaStream_t stream) {
  if (direction == 1) {
    switch (method) {
      case CUGEO_PROJ_CUDA_WEB_MERCATOR:
        return launch_projection<CUGEO_PROJ_CUDA_WEB_MERCATOR, 1>(
            io, parameters, blocks, stream);
      case CUGEO_PROJ_CUDA_MERCATOR:
        return launch_projection<CUGEO_PROJ_CUDA_MERCATOR, 1>(
            io, parameters, blocks, stream);
      case CUGEO_PROJ_CUDA_EQUIDISTANT_CYLINDRICAL:
        return launch_projection<CUGEO_PROJ_CUDA_EQUIDISTANT_CYLINDRICAL, 1>(
            io, parameters, blocks, stream);
      default:
        return cudaErrorInvalidValue;
    }
  }

  switch (method) {
    case CUGEO_PROJ_CUDA_WEB_MERCATOR:
      return launch_projection<CUGEO_PROJ_CUDA_WEB_MERCATOR, 2>(
          io, parameters, blocks, stream);
    case CUGEO_PROJ_CUDA_MERCATOR:
      return launch_projection<CUGEO_PROJ_CUDA_MERCATOR, 2>(
          io, parameters, blocks, stream);
    case CUGEO_PROJ_CUDA_EQUIDISTANT_CYLINDRICAL:
      return launch_projection<CUGEO_PROJ_CUDA_EQUIDISTANT_CYLINDRICAL, 2>(
          io, parameters, blocks, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

CylindricalParameters load_parameters(const cugeo_proj_cuda_plan& plan) {
  const double* values = plan.parameters;
  return CylindricalParameters{
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_SEMI_MAJOR_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_ECCENTRICITY],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_SCALE_FACTOR],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_CENTRAL_MERIDIAN_RADIANS],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_FALSE_EASTING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_FALSE_NORTHING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_COSINE_STANDARD_PARALLEL],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_FORWARD_LONGITUDE_MIN_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_FORWARD_LONGITUDE_MAX_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_FORWARD_LATITUDE_MIN_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_FORWARD_LATITUDE_MAX_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_INVERSE_EASTING_MIN_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_INVERSE_EASTING_MAX_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_INVERSE_NORTHING_MIN_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_INVERSE_NORTHING_MAX_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_INVERSE_SEMI_MAJOR],
      values[CUGEO_PROJ_CUDA_SLOT_CYLINDRICAL_INVERSE_SCALE_FACTOR],
  };
}

}  // namespace

#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
extern "C" cudaError_t cugeo_proj_qualification_configure_cylindrical(
    CugeoProjQualificationSolverRecord* records, uint32_t record_count,
    uint32_t forced_iteration_cap, cudaStream_t stream) {
  return cugeo_proj_qualification_configure_translation_unit(
      records, record_count, forced_iteration_cap, stream);
}
#endif

// Accepts a plan whose header, cylindrical parameters and variant the launch
// can run; returns cudaErrorInvalidValue otherwise.
extern "C" cudaError_t cugeo_proj_validate_cylindrical(const cugeo_proj_cuda_plan* plan) {
  if (plan == nullptr ||
      plan->argument_layout_version != CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION ||
      (plan->direction != 1 && plan->direction != 2)) {
    return cudaErrorInvalidValue;
  }

  const CylindricalParameters parameters = load_parameters(*plan);
  if (!valid_parameters(parameters, plan->method)) {
    return cudaErrorInvalidValue;
  }
  if ((plan->method == CUGEO_PROJ_CUDA_MERCATOR &&
       plan->variant != CUGEO_PROJ_CUDA_VARIANT_CYLINDRICAL_PROFILE_GENERIC &&
       plan->variant !=
           CUGEO_PROJ_CUDA_VARIANT_CYLINDRICAL_PROFILE_MERCATOR_VARIANT_B) ||
      (plan->method != CUGEO_PROJ_CUDA_MERCATOR &&
       plan->variant != CUGEO_PROJ_CUDA_VARIANT_CYLINDRICAL_PROFILE_GENERIC)) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

extern "C" cudaError_t cugeo_proj_launch_cylindrical(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream) {
  const CylindricalParameters parameters = load_parameters(*plan);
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

  cudaError_t result;
  if (plan->method == CUGEO_PROJ_CUDA_MERCATOR && plan->direction == 1 &&
      plan->variant ==
          CUGEO_PROJ_CUDA_VARIANT_CYLINDRICAL_PROFILE_MERCATOR_VARIANT_B) {
    result = launch_mercator_b_forward_exact(io, blocks, stream);
  } else {
    result = launch_selected(io, parameters, plan->method, plan->direction,
                             blocks, stream);
  }
  if (result != cudaSuccess) return result;

  if (io.has_output_validity) {
    CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
    cugeo_proj_validity_kernel<<<validity_blocks, kThreads, 0, stream>>>(io);
    result = cugeo_proj_cuda_launch_result();
  }
  return result;
}
