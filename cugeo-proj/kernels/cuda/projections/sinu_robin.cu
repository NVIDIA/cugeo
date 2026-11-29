// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT

// Native fp64 Sinusoidal and Robinson projection kernels.
//
// The Sinusoidal formulas are the published definitions; no PROJ code is used
// for them. The Robinson table rows, representation and interval convention are
// those of PROJ 9.4.0's robin.cpp. The coefficient members are stored as
// their exact IEEE-754 binary32 bit patterns and promoted to fp64 for
// evaluation. This deliberately retains PROJ's float-table semantics without
// materializing per-thread coefficient arrays. Modified for cugeo-proj's
// prepared parameters, strided buffers, validity, row-status, domain,
// in-place, and caller-stream contracts. See THIRD_PARTY_NOTICES.md.

#include "../common/runtime.cuh"
#include "../common/qualification_telemetry.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHalfPi = 0.5 * kPi;
constexpr double kTwoPi = 2.0 * kPi;
#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
constexpr uint32_t kTelemetrySinusoidalMeridionalInverse = 8;
constexpr uint32_t kTelemetryRobinsonNewtonInverse = 9;
constexpr uint32_t kTelemetryRobinsonBracketedInverse = 10;
#endif
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;
constexpr double kRobinsonFx = 0.8487;
constexpr double kRobinsonFy = 1.3523;
constexpr double kRobinsonIntervalScale = 180.0 / (5.0 * kPi);
constexpr unsigned kThreads = 256;
constexpr unsigned kRobinsonInverseThreads = 64;

// cugeo_proj_cuda_plan::parameters layout version 2 for method 13, Sinusoidal:
//
//   0  a                         semi-major axis or sphere radius, metres
//   1  es                        eccentricity squared; zero selects sphere
//  2..9 c0..c7                  normalized meridional Fourier coefficients
//  10  meridional_pole           normalized meridional arc at pi/2
//  11  lam0                      central meridian, radians
//  12  x0                        false easting, metres
//  13  y0                        false northing, metres
//  14  forward_lon_min           geographic longitude lower bound, degrees
//  15  forward_lon_max           geographic longitude upper bound, degrees
//  16  forward_lat_min           geographic latitude lower bound, degrees
//  17  forward_lat_max           geographic latitude upper bound, degrees
//  18  inverse_x_min             projected easting lower bound, metres
//  19  inverse_x_max             projected easting upper bound, metres
//  20  inverse_y_min             projected northing lower bound, metres
//  21  inverse_y_max             projected northing upper bound, metres
//
// The c0..c7 values are prepared from es using the reviewed seventh-order
// binomial derivation. The launcher verifies their shape and the pole value;
// setup owns the full coefficient derivation.
struct SinusoidalParameters {
  double a;
  double inverse_a;
  double es;
  double coefficients[8];
  double meridional_pole;
  double lam0;
  double x0;
  double y0;
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
  double inverse_x_min;
  double inverse_x_max;
  double inverse_y_min;
  double inverse_y_max;
};

// Compact launch payload for the registered spherical inverse. Coefficients
// and ellipsoid state are irrelevant on this lane and need not occupy kernel
// argument or local state.
struct SphericalSinusoidalParameters {
  double a;
  double inverse_a;
  double lam0;
  double x0;
  double y0;
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
  double inverse_x_min;
  double inverse_x_max;
  double inverse_y_min;
  double inverse_y_max;
};

// cugeo_proj_cuda_plan::parameters layout version 2 for method 18, Robinson:
//
//   0  a                         selected spherical radius, metres
//   1  lam0                      central meridian, radians
//   2  x0                        false easting, metres
//   3  y0                        false northing, metres
//   4  forward_lon_min           geographic longitude lower bound, degrees
//   5  forward_lon_max           geographic longitude upper bound, degrees
//   6  forward_lat_min           geographic latitude lower bound, degrees
//   7  forward_lat_max           geographic latitude upper bound, degrees
//   8  inverse_x_min             projected easting lower bound, metres
//   9  inverse_x_max             projected easting upper bound, metres
//  10  inverse_y_min             projected northing lower bound, metres
//  11  inverse_y_max             projected northing upper bound, metres
//
// Axis and unit normalization are separate prepared stages for both methods.
// These kernels consume/produce longitude-latitude degrees on the geographic
// side and easting-northing metres on the projected side.
struct RobinsonParameters {
  double a;
  double lam0;
  double x0;
  double y0;
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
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

struct RobinsonBits {
  uint32_t c0;
  uint32_t c1;
  uint32_t c2;
  uint32_t c3;
};

// Exact binary32 encodings of the 19 PROJ Robinson table rows. Keeping these
// in constant memory avoids the 1.1-1.2 KiB per-thread stack generated by a
// local-array implementation on sm_89.
__device__ __constant__ RobinsonBits kRobinsonX[19] = {
    {0x3f800000u, 0x23ccbfe8u, 0xb8960debu, 0x3650ba8cu},
    {0x3f7fa440u, 0xb9fcd58fu, 0xb7d0d9e6u, 0xb5b2a160u},
    {0x3f7ed289u, 0xba59d97bu, 0xb83c2898u, 0xb5846ecau},
    {0x3f7d70a4u, 0xbab16c9fu, 0xb87a3c83u, 0x3676ce68u},
    {0x3f7b7176u, 0xbadb7836u, 0xb696d7cbu, 0xb6c011bbu},
    {0x3f791687u, 0xbb0cd0deu, 0xb8bd7e19u, 0x32a0f0e6u},
    {0x3f75c28fu, 0xbb47f0c5u, 0xb8bce73du, 0x35dd590du},
    {0x3f7154cau, 0xbb7addd7u, 0xb8890665u, 0xb62f843bu},
    {0x3f6bedfau, 0xbb994561u, 0xb8db4c97u, 0x36a17a75u},
    {0x3f656d5du, 0xbbafb5a5u, 0xb807d317u, 0xb6b65874u},
    {0x3f5e2eb2u, 0xbbc7ad13u, 0xb8eedc86u, 0x365f2051u},
    {0x3f55c28fu, 0xbbe4d3bfu, 0xb8864552u, 0x357af9e5u},
    {0x3f4c710du, 0xbbf78258u, 0xb851b80fu, 0x357b12fau},
    {0x3f427bb3u, 0xbc02cc23u, 0xb816df91u, 0xb618c1d9u},
    {0x3f37f62bu, 0xbc0b7cecu, 0xb8930aa6u, 0xb710cadbu},
    {0x3f2c56d6u, 0xbc21949bu, 0xb9514365u, 0x37a10a1au},
    {0x3f1f0d84u, 0xbc2ab042u, 0x38b95f41u, 0x36d16593u},
    {0x3f127bb3u, 0xbc14899au, 0x393ed741u, 0x36d16593u},
    {0x3f083e42u, 0xbbde19bcu, 0x39907f7bu, 0x36d16593u},
};

__device__ __constant__ RobinsonBits kRobinsonY[19] = {
    {0xa2bfffffu, 0x3c4b295fu, 0x21b33356u, 0xaeb9e142u},
    {0x3d7df3b6u, 0x3c4b295fu, 0xb0ae4352u, 0x2fe85993u},
    {0x3dfdf3b6u, 0x3c4b295fu, 0x31ae433cu, 0xb0dcbb82u},
    {0x3e3e76c9u, 0x3c4b28f3u, 0xb2a35f01u, 0x31ce35eeu},
    {0x3e7df3b6u, 0x3c4b2a35u, 0x33987acfu, 0xb2c06a1fu},
    {0x3e9eb852u, 0x3c4b2604u, 0xb48e44e9u, 0x33b386d1u},
    {0x3ebe76c9u, 0x3c4b3588u, 0x3584bd32u, 0xb4a78021u},
    {0x3ede353fu, 0x3c4afc7eu, 0xb677b1b2u, 0xb4e9df4bu},
    {0x3efdd97fu, 0x3c49d8fdu, 0xb72b8ce6u, 0xb4b98052u},
    {0x3f0e9e1bu, 0x3c47bf47u, 0xb78140a5u, 0xb51c4e87u},
    {0x3f1e1b09u, 0x3c4481a5u, 0xb7ca8569u, 0xb50d0432u},
    {0x3f2d4952u, 0x3c3fe7e2u, 0xb8064fafu, 0xb50a9f15u},
    {0x3f3c0ebfu, 0x3c3a068cu, 0xb826ccffu, 0xb5237dbcu},
    {0x3f4a511au, 0x3c32c2cbu, 0xb84d1e7cu, 0xb58c940cu},
    {0x3f57ef9eu, 0x3c29761bu, 0xb88781eau, 0xb0c0edb6u},
    {0x3f64c2f8u, 0x3c1edf94u, 0xb8878d30u, 0xb70f6516u},
    {0x3f707c85u, 0x3c09c7e0u, 0xb94a355du, 0xb68d48c7u},
    {0x3f79e1b1u, 0x3bca0609u, 0xb98637bdu, 0xb68d48c7u},
    {0x3f800000u, 0x3b579426u, 0xb9a754ccu, 0xb68d48c7u},
};

struct Polynomial {
  double c0;
  double c1;
  double c2;
  double c3;
};

__host__ inline bool finite(double value) { return std::isfinite(value); }

__host__ inline bool ordered_finite(double lower, double upper) {
  return finite(lower) && finite(upper) && lower <= upper;
}

__host__ uint64_t combination(unsigned n, unsigned k) {
  k = k < n - k ? k : n - k;
  uint64_t value = 1;
  for (unsigned index = 0; index < k; ++index) {
    value = value * (n - index) / (index + 1);
  }
  return value;
}

__host__ double sine_power_fourier(unsigned power, unsigned harmonic) {
  if (harmonic > power) return 0.0;
  const double denominator = static_cast<double>(uint64_t{1} << (2 * power));
  if (harmonic == 0) {
    return static_cast<double>(combination(2 * power, power)) / denominator;
  }
  const double sign = harmonic % 2 == 0 ? 1.0 : -1.0;
  return 2.0 * sign *
         static_cast<double>(combination(2 * power, power - harmonic)) /
         denominator;
}

__host__ void expected_meridional_coefficients(double es, double* output) {
  double binomial[8]{};
  binomial[0] = 1.0;
  for (unsigned order = 1; order <= 7; ++order) {
    binomial[order] = binomial[order - 1] * (2 * order + 1) /
                      static_cast<double>(2 * order);
  }
  for (unsigned harmonic = 0; harmonic <= 7; ++harmonic) {
    double coefficient = harmonic == 0 ? 1.0 : 0.0;
    double es_power = 1.0;
    for (unsigned order = 1; order <= 7; ++order) {
      es_power *= es;
      double term =
          binomial[order] * sine_power_fourier(order, harmonic) -
          binomial[order - 1] * sine_power_fourier(order - 1, harmonic);
      if (harmonic != 0) term /= static_cast<double>(2 * harmonic);
      coefficient += term * es_power;
    }
    output[harmonic] = coefficient;
  }
}

__host__ bool valid_common_parameters(double a, double lam0, double x0,
                                      double y0, double forward_lon_min,
                                      double forward_lon_max,
                                      double forward_lat_min,
                                      double forward_lat_max,
                                      double inverse_x_min,
                                      double inverse_x_max,
                                      double inverse_y_min,
                                      double inverse_y_max) {
  return finite(a) && a > 0.0 && finite(lam0) && finite(x0) && finite(y0) &&
         ordered_finite(forward_lon_min, forward_lon_max) &&
         ordered_finite(forward_lat_min, forward_lat_max) &&
         forward_lat_min >= -90.0 && forward_lat_max <= 90.0 &&
         ordered_finite(inverse_x_min, inverse_x_max) &&
         ordered_finite(inverse_y_min, inverse_y_max);
}

__host__ bool valid_parameters(const SinusoidalParameters& p) {
  if (!valid_common_parameters(
          p.a, p.lam0, p.x0, p.y0, p.forward_lon_min, p.forward_lon_max,
          p.forward_lat_min, p.forward_lat_max, p.inverse_x_min,
          p.inverse_x_max, p.inverse_y_min, p.inverse_y_max) ||
      p.a > 6400000.0 || !finite(p.es) || p.es < 0.0 || p.es > 0.012 ||
      !finite(p.meridional_pole) || p.meridional_pole <= 0.0) {
    return false;
  }
  double expected_coefficients[8];
  expected_meridional_coefficients(p.es, expected_coefficients);
  for (unsigned index = 0; index < 8; ++index) {
    const double actual = p.coefficients[index];
    const double expected = expected_coefficients[index];
    const double tolerance =
        8.0 * DBL_EPSILON * fmax(1.0, std::abs(expected));
    if (!finite(actual) || std::abs(actual - expected) > tolerance) {
      return false;
    }
  }
  const double expected_pole = expected_coefficients[0] * kHalfPi;
  const double tolerance = 32.0 * DBL_EPSILON * expected_pole;
  return std::abs(p.meridional_pole - expected_pole) <= tolerance;
}

__host__ bool valid_parameters(const RobinsonParameters& p) {
  return valid_common_parameters(
      p.a, p.lam0, p.x0, p.y0, p.forward_lon_min, p.forward_lon_max,
      p.forward_lat_min, p.forward_lat_max, p.inverse_x_min, p.inverse_x_max,
      p.inverse_y_min, p.inverse_y_max);
}

template <typename Parameters>
__device__ __forceinline__ bool geographic_domain(double lon, double lat,
                                                   const Parameters& p) {
  return isfinite(lon) && isfinite(lat) && lon >= p.forward_lon_min &&
         lon <= p.forward_lon_max && lat >= p.forward_lat_min &&
         lat <= p.forward_lat_max;
}

template <typename Parameters>
__device__ __forceinline__ bool projected_domain(double x, double y,
                                                  const Parameters& p) {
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

template <typename Parameters>
__device__ __forceinline__ double represented_longitude(
  double lam, const Parameters& p) {
  const double unwrapped = lam + p.lam0;
  double wrapped = unwrapped;
  if (wrapped > kPi || wrapped < -kPi) {
    wrapped -= kTwoPi * rint(wrapped / kTwoPi);
  }
  double lon = wrapped * kRadiansToDegrees;
  if (fabs(fabs(unwrapped) - kPi) <= 4.0 * DBL_EPSILON) {
    lon = copysign(180.0, unwrapped);
  }
  const double midpoint =
      p.forward_lon_min + 0.5 * (p.forward_lon_max - p.forward_lon_min);
  if (lon < p.forward_lon_min || lon > p.forward_lon_max) {
    lon += 360.0 * rint((midpoint - lon) / 360.0);
  }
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

// Evaluate the seventh-order normalized meridional arc and optionally its
// derivative using one sincos pair plus trigonometric recurrence. The
// recurrence removes six transcendental calls from the direct formulation.
__device__ __forceinline__ double meridional_arc(
    double phi, const SinusoidalParameters& p, double* derivative) {
  double sin_two;
  double cos_two;
  sincos(2.0 * phi, &sin_two, &cos_two);
  double arc = p.coefficients[0] * phi;
  double arc_derivative = p.coefficients[0];
  double previous_sin = 0.0;
  double current_sin = sin_two;
  double previous_cos = 1.0;
  double current_cos = cos_two;
  const double two_cos = 2.0 * cos_two;

  #pragma unroll
  for (int harmonic = 1; harmonic <= 7; ++harmonic) {
    const double coefficient = p.coefficients[harmonic];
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

__device__ __forceinline__ bool inverse_meridional_arc(
    double target, const SinusoidalParameters& p, double* phi_out) {
  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  double lower = -kHalfPi;
  double upper = kHalfPi;
  double phi = fmin(fmax(target / p.coefficients[0], lower), upper);
  // Near a pole, a meridional residual that is harmless in northing can move
  // cos(phi) enough to make longitude reconstruction fail spuriously. Solve
  // the normalized series to its fp64 evaluation floor, then apply the metre
  // budget to the reconstructed coordinate rather than stopping early here.
  const double tolerance =
      2.0 * DBL_EPSILON * (1.0 + fabs(target));

  constexpr int kMaximumIterations = 8;
  #pragma unroll 1
  for (int iteration = 0; iteration < kMaximumIterations; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
        kTelemetrySinusoidalMeridionalInverse, iteration);
    double derivative;
    const double residual = meridional_arc(phi, p, &derivative) - target;
    if (!isfinite(residual) || !isfinite(derivative) || derivative <= 0.0) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetrySinusoidalMeridionalInverse, false, false);
    }
    if (fabs(residual) <= tolerance) break;
    if (residual < 0.0)
      lower = phi;
    else
      upper = phi;
    const double candidate = phi - residual / derivative;
    phi = isfinite(candidate) && candidate > lower && candidate < upper
              ? candidate
              : lower + 0.5 * (upper - lower);
  }

  const double residual = meridional_arc(phi, p, nullptr) - target;
  *phi_out = phi;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetrySinusoidalMeridionalInverse,
      isfinite(phi) && isfinite(residual) && fabs(residual) <= tolerance,
      false);
}

__device__ __forceinline__ RowResult sinusoidal_forward(
    double lon, double lat, const SinusoidalParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p)) return static_cast<RowResult>(
        cugeo_proj_geographic_bound_status(lon, lat));

  const double lam = normalized_delta_longitude(lon, p.lam0);
  const double phi = lat * kDegreesToRadians;
  double sin_phi;
  double cos_phi;
  sincos(phi, &sin_phi, &cos_phi);
  double x_scale = cos_phi;
  double normalized_y = phi;
  if (p.es != 0.0) {
    const double one_minus = fma(-p.es, sin_phi * sin_phi, 1.0);
    if (!(one_minus > 0.0) || !isfinite(one_minus)) {
      return RowResult::kNumericalFailure;
    }
    x_scale *= rsqrt(one_minus);
    normalized_y = meridional_arc(phi, p, nullptr);
  }
  const double x = fma(p.a, lam * x_scale, p.x0);
  const double y = fma(p.a, normalized_y, p.y0);
  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

template <bool Sphere, bool Canonical = false, typename Parameters>
__device__ __forceinline__ RowResult sinusoidal_inverse(
    double x, double y, const Parameters& p, double* out_lon,
    double* out_lat) {
  if constexpr (Canonical) {
    if (x < p.inverse_x_min || x > p.inverse_x_max ||
        y < p.inverse_y_min || y > p.inverse_y_max) {
      return RowResult::kOutsideLimits;
    }
  } else if (!projected_domain(x, y, p)) {
    return RowResult::kOutsideLimits;
  }

  const double normalized_x = (x - p.x0) * p.inverse_a;
  double normalized_y = (y - p.y0) * p.inverse_a;
  double pole;
  if constexpr (Sphere) {
    pole = kHalfPi;
  } else {
    pole = p.meridional_pole;
  }
  const double pole_tolerance = 64.0 * DBL_EPSILON * (1.0 + pole);
  if (fabs(normalized_y) > pole + pole_tolerance) {
    // PROJ's ellipsoidal inverse rejects a latitude more than EPS10 beyond a
    // pole; normalized northing grows at most 1.0034 times as fast there. Its
    // spherical inverse rejects none.
    if constexpr (!Sphere) {
      if (fabs(normalized_y) - pole > 1.01e-10) return RowResult::kOutOfDomain;
    }
    return RowResult::kOutsideLimits;
  }
  if (fabs(normalized_y) > pole) normalized_y = copysign(pole, normalized_y);

  double phi = normalized_y;
  if constexpr (!Sphere) {
    if (!inverse_meridional_arc(normalized_y, p, &phi)) {
      return RowResult::kNumericalFailure;
    }
  }

  double denominator;
  if constexpr (Sphere) {
    // The spherical inverse needs only cosine. Keeping this as its own
    // compile-time lane avoids an unused sine and all ellipsoidal solver state.
    denominator = cos(phi);
  } else {
    double sin_phi;
    double cos_phi;
    sincos(phi, &sin_phi, &cos_phi);
    const double one_minus = fma(-p.es, sin_phi * sin_phi, 1.0);
    if (!(one_minus > 0.0) || !isfinite(one_minus)) {
      return RowResult::kNumericalFailure;
    }
    denominator = cos_phi * rsqrt(one_minus);
  }

  double lam;
  if (fabs(normalized_y) == pole) {
    // Longitude is indeterminate at a pole. Only the collapsed central
    // easting is in the inverse image; return the selected central meridian.
    if (fabs(normalized_x) > 128.0 * DBL_EPSILON) {
      return RowResult::kOutsideLimits;
    }
    lam = 0.0;
  } else {
    if ((!Canonical && !isfinite(denominator)) || denominator <= 0.0) {
      return RowResult::kNumericalFailure;
    }
    lam = normalized_x / denominator;
    const double lam_tolerance = 64.0 * DBL_EPSILON * kPi;
    if (!isfinite(lam)) return RowResult::kNumericalFailure;
    if (fabs(lam) > kPi + lam_tolerance) {
      // Within a few ulps of the meridional pole, normalized northing can no
      // longer distinguish every representable latitude while easting still
      // carries a physically tiny longitude signal. Accept only an excess
      // inside one quarter of the operation's metre budget and return the
      // nearest legal outline longitude.
      const double outline_excess =
          fabs(normalized_x) - kPi * denominator;
      if (fabs(phi) < kHalfPi - 1.0e-10 || outline_excess < 0.0 ||
          outline_excess > 2.5e-7 / p.a) {
        return RowResult::kOutsideLimits;
      }
      lam = copysign(kPi, lam);
    }
    if (fabs(lam) > kPi) lam = copysign(kPi, lam);
  }

  double lon;
  double lat;
  if constexpr (Canonical) {
    lon = lam * kRadiansToDegrees;
    lat = phi * kRadiansToDegrees;
  } else {
    lon = snap_boundary(represented_longitude(lam, p), p.forward_lon_min,
                        p.forward_lon_max);
    lat = snap_boundary(phi * kRadiansToDegrees, p.forward_lat_min,
                        p.forward_lat_max);
    if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
    if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
  }
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

__device__ __forceinline__ double float_from_bits(uint32_t bits) {
  return static_cast<double>(__uint_as_float(bits));
}

__device__ __forceinline__ Polynomial load_polynomial(
    const RobinsonBits* table, int row) {
  const RobinsonBits bits = table[row];
  return Polynomial{float_from_bits(bits.c0), float_from_bits(bits.c1),
                    float_from_bits(bits.c2), float_from_bits(bits.c3)};
}

__device__ __forceinline__ double polynomial_value(const Polynomial& p,
                                                    double z) {
  return fma(z, fma(z, fma(z, p.c3, p.c2), p.c1), p.c0);
}

__device__ __forceinline__ double polynomial_derivative(
    const Polynomial& p, double z) {
  return fma(z, fma(3.0 * p.c3, z, 2.0 * p.c2), p.c1);
}

__device__ __forceinline__ RowResult robinson_forward(
    double lon, double lat, const RobinsonParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p)) return static_cast<RowResult>(
        cugeo_proj_geographic_bound_status(lon, lat));

  const double lam = normalized_delta_longitude(lon, p.lam0);
  const double phi = lat * kDegreesToRadians;
  const double abs_phi = fabs(phi);
  int interval = static_cast<int>(floor(abs_phi * kRobinsonIntervalScale +
                                        1.0e-15));
  if (interval > 18) interval = 18;
  const double z = abs_phi * kRadiansToDegrees - 5.0 * interval;
  const double x_scale = polynomial_value(load_polynomial(kRobinsonX, interval), z);
  double y_scale = polynomial_value(load_polynomial(kRobinsonY, interval), z);
  if (phi < 0.0) y_scale = -y_scale;

  const double x = fma(p.a * kRobinsonFx, x_scale * lam, p.x0);
  const double y = fma(p.a * kRobinsonFy, y_scale, p.y0);
  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

__device__ __forceinline__ bool inverse_robinson_y_bracketed(
    double target, const RobinsonParameters& p, const Polynomial& curve,
    double* z_out) {
  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  double lower = 0.0;
  double upper = 5.0;
  // The binary32 cubics are not exactly continuous at every five-degree
  // knot. PROJ's interval is selected by adjacent c0 values and its Newton
  // solve can therefore land just beyond z=5. Extend only when the selected
  // cubic does not yet bracket the target at its nominal endpoint.
  if (polynomial_value(curve, upper) < target) upper = 5.01;
  if (polynomial_value(curve, lower) > target ||
      polynomial_value(curve, upper) < target) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
        kTelemetryRobinsonBracketedInverse, false, false);
  }
  double z = lower + 0.5 * (upper - lower);
  const double tolerance =
      fmax(32.0 * DBL_EPSILON * (1.0 + target),
           2.5e-7 / (p.a * kRobinsonFy));

  constexpr int kMaximumIterations = 8;
  #pragma unroll 1
  for (int iteration = 0; iteration < kMaximumIterations; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(
        kTelemetryRobinsonBracketedInverse, iteration);
    const double residual = polynomial_value(curve, z) - target;
    const double derivative = polynomial_derivative(curve, z);
    if (!isfinite(residual) || !isfinite(derivative)) {
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
          kTelemetryRobinsonBracketedInverse, false, false);
    }
    if (fabs(residual) <= tolerance) break;
    if (residual < 0.0)
      lower = z;
    else
      upper = z;
    const double candidate = z - residual / derivative;
    z = derivative > 0.0 && isfinite(candidate) && candidate > lower &&
                candidate < upper
            ? candidate
            : lower + 0.5 * (upper - lower);
  }

  const double residual = polynomial_value(curve, z) - target;
  *z_out = z;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(
      kTelemetryRobinsonBracketedInverse,
      isfinite(z) && z >= lower && z <= upper && isfinite(residual) &&
          fabs(residual) <= tolerance,
      false);
}

__device__ __forceinline__ bool inverse_robinson_y(
    double target, const RobinsonParameters& p, const RobinsonBits* y_table,
    int* interval_out, double* z_out) {
  CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE();
  int interval = min(static_cast<int>(target * 18.0), 17);
  // A table knot is reached through two fp64 scale operations in the forward
  // and two inverse scale operations here. Snap values inside a conservative
  // eight-epsilon relative envelope before final interval selection. This
  // preserves PROJ's upper-interval convention at the discontinuous binary32
  // knots while leaving materially one-sided inputs on their original curve.
  while (interval > 0) {
    const double knot = float_from_bits(y_table[interval].c0);
    const double tolerance = 8.0 * DBL_EPSILON * fabs(knot);
    if (knot - target > tolerance) {
      --interval;
      continue;
    }
    if (fabs(target - knot) <= tolerance) target = knot;
    break;
  }
  while (interval < 18) {
    const double knot = float_from_bits(y_table[interval + 1].c0);
    const double tolerance = 8.0 * DBL_EPSILON * fabs(knot);
    if (target >= knot) {
      if (target - knot <= tolerance) target = knot;
      ++interval;
      continue;
    }
    if (knot - target <= tolerance) {
      target = knot;
      ++interval;
    }
    break;
  }
  if (interval == 18) {
    *interval_out = interval;
    *z_out = 0.0;
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryRobinsonNewtonInverse, true,
                                        false);
  }

  const Polynomial curve = load_polynomial(y_table, interval);
  const double next = float_from_bits(y_table[interval + 1].c0);
  const double span = next - curve.c0;
  if (!(span > 0.0) || !isfinite(span)) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryRobinsonNewtonInverse, false,
                                        false);
  }

  double z = 5.0 * (target - curve.c0) / span;
#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
  if (cugeo_proj_qualification_force_guarded_path()) {
    const bool bracketed =
        inverse_robinson_y_bracketed(target, p, curve, &z);
    CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryRobinsonNewtonInverse,
                                        bracketed, true);
  }
#endif
  bool usable = isfinite(z);
  bool correction_converged = false;
  // This is the common PROJ path: four bounded Newton
  // updates from the adjacent-knot linear estimate. Residual acceptance below
  // makes correction-only convergence safe. The more expensive bracketed
  // solver stays out of the hot instruction path unless the cubic is poorly
  // conditioned or a seam discontinuity defeats the direct updates.
  #pragma unroll
  for (int iteration = 0; iteration < 4; ++iteration) {
    CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(kTelemetryRobinsonNewtonInverse,
                                           iteration);
    const double residual = polynomial_value(curve, z) - target;
    const double derivative = polynomial_derivative(curve, z);
    usable = usable && isfinite(residual) && isfinite(derivative) &&
             derivative > 0.0;
    if (usable) {
      const double correction = residual / derivative;
      z -= correction;
      // One picodegree is about 0.11 micrometres on the selected sphere.
      // The strict residual check below remains authoritative, while this
      // avoids redundant third/fourth updates for the usual cubic intervals.
      if (fabs(correction) <= 1.0e-12) {
        correction_converged = true;
        break;
      }
    }
  }
  const double tolerance =
      fmax(32.0 * DBL_EPSILON * (1.0 + target),
           2.5e-7 / (p.a * kRobinsonFy));
  if (!(usable && correction_converged && isfinite(z) && z >= 0.0 &&
        z <= 5.01)) {
    const double residual = polynomial_value(curve, z) - target;
    if (!(usable && isfinite(z) && z >= 0.0 && z <= 5.01 &&
          isfinite(residual) && fabs(residual) <= tolerance)) {
      const bool bracketed =
          inverse_robinson_y_bracketed(target, p, curve, &z);
      CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryRobinsonNewtonInverse,
                                          bracketed, true);
    }
  }
  *interval_out = interval;
  *z_out = z;
  CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(kTelemetryRobinsonNewtonInverse, true,
                                      false);
}

template <bool Canonical = false>
__device__ __forceinline__ RowResult robinson_inverse(
    double x, double y, const RobinsonParameters& p,
    const RobinsonBits* x_table, const RobinsonBits* y_table,
    double* out_lon, double* out_lat) {
  if constexpr (Canonical) {
    if (x < p.inverse_x_min || x > p.inverse_x_max ||
        y < p.inverse_y_min || y > p.inverse_y_max) {
      return RowResult::kOutsideLimits;
    }
  } else if (!projected_domain(x, y, p)) {
    return RowResult::kOutsideLimits;
  }

  const double normalized_x = (x - p.x0) / p.a;
  // Preserve PROJ's normalization order. At table seams, folding these two
  // divisions into one changes the final bit and can select the adjacent
  // discontinuous cubic interval.
  const double projected_y = (y - p.y0) / p.a;
  double normalized_y = projected_y / kRobinsonFy;
  const double outline_tolerance = 64.0 * DBL_EPSILON;
  if (fabs(normalized_y) > 1.0 + outline_tolerance) {
    // PROJ's robin rejects beyond its ONEEPS, 1.000001.
    return fabs(normalized_y) > 1.000001 ? RowResult::kOutOfDomain
                                         : RowResult::kOutsideLimits;
  }
  if (fabs(normalized_y) > 1.0) normalized_y = copysign(1.0, normalized_y);
  const double target = fabs(normalized_y);

  int interval;
  double z;
  double phi_degrees;
  double x_scale;
  if (target == 1.0) {
    interval = 18;
    z = 0.0;
    phi_degrees = 90.0;
    x_scale = float_from_bits(x_table[18].c0);
  } else {
    if (!inverse_robinson_y(target, p, y_table, &interval, &z)) {
      return RowResult::kNumericalFailure;
    }
    phi_degrees = 5.0 * interval + z;
    x_scale = polynomial_value(load_polynomial(x_table, interval), z);
  }
  if (!(x_scale > 0.0) || !isfinite(x_scale)) {
    return RowResult::kNumericalFailure;
  }

  // Match PROJ's two-step inverse scaling at table seams.
  double lam = (normalized_x / kRobinsonFx) / x_scale;
  const double lam_tolerance = 64.0 * DBL_EPSILON * kPi;
  if (!isfinite(lam)) return RowResult::kNumericalFailure;
  if (fabs(lam) > kPi + lam_tolerance) return RowResult::kOutsideLimits;
  if (fabs(lam) > kPi) lam = copysign(kPi, lam);
  if (normalized_y < 0.0) phi_degrees = -phi_degrees;

  if constexpr (Canonical) {
    *out_lon = lam * kRadiansToDegrees;
    *out_lat = phi_degrees;
  } else {
    const double lon = snap_boundary(represented_longitude(lam, p),
                                     p.forward_lon_min, p.forward_lon_max);
    const double lat = snap_boundary(phi_degrees, p.forward_lat_min,
                                     p.forward_lat_max);
    if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
    if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
    *out_lon = lon;
    *out_lat = lat;
  }
  return RowResult::kOk;
}

template <uint32_t Method, uint32_t Direction, bool Sphere = false,
          typename Parameters>
__global__ __launch_bounds__(kThreads) void sinu_robin_kernel(
    cugeo_proj_device_io io, Parameters parameters) {
  __shared__ RobinsonBits shared_x[19];
  __shared__ RobinsonBits shared_y[19];
  if constexpr (Method == CUGEO_PROJ_CUDA_ROBINSON && Direction == 2) {
    if (threadIdx.x < 19) {
      shared_x[threadIdx.x] = kRobinsonX[threadIdx.x];
      shared_y[threadIdx.x] = kRobinsonY[threadIdx.x];
    }
    __syncthreads();
  }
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
    if constexpr (Method == CUGEO_PROJ_CUDA_SINUSOIDAL) {
      if constexpr (Direction == 1) {
        result = sinusoidal_forward(first, second, parameters, &out_first,
                                    &out_second);
      } else {
        result = sinusoidal_inverse<Sphere>(first, second, parameters,
                                            &out_first, &out_second);
      }
    } else {
      if constexpr (Direction == 1) {
        result = robinson_forward(first, second, parameters, &out_first,
                                  &out_second);
      } else {
        result = robinson_inverse(first, second, parameters, shared_x,
                                  shared_y, &out_first, &out_second);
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

__global__ __launch_bounds__(kThreads) void sinusoidal_sphere_inverse_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count, SphericalSinusoidalParameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const double first = x[row];
  const double second = y[row];
  double longitude = NAN;
  double latitude = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    status = static_cast<uint8_t>(sinusoidal_inverse<true, true>(
        first, second, parameters, &longitude, &latitude));
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    longitude = NAN;
    latitude = NAN;
  }
  out_x[row] = longitude;
  out_y[row] = latitude;
  status_out[row] = status;
}

__global__ __launch_bounds__(kRobinsonInverseThreads)
void robinson_inverse_constant_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count, RobinsonParameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const double first = x[row];
  const double second = y[row];
  double longitude = NAN;
  double latitude = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    status = static_cast<uint8_t>(robinson_inverse(
        first, second, parameters, kRobinsonX, kRobinsonY, &longitude,
        &latitude));
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    longitude = NAN;
    latitude = NAN;
  }
  out_x[row] = longitude;
  out_y[row] = latitude;
  status_out[row] = status;
}

__global__ __launch_bounds__(kRobinsonInverseThreads)
void robinson_inverse_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count, RobinsonParameters parameters) {
  __shared__ RobinsonBits shared_x[19];
  __shared__ RobinsonBits shared_y[19];
  if (threadIdx.x < 19) {
    shared_x[threadIdx.x] = kRobinsonX[threadIdx.x];
    shared_y[threadIdx.x] = kRobinsonY[threadIdx.x];
  }
  __syncthreads();
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const double first = x[row];
  const double second = y[row];
  double longitude = NAN;
  double latitude = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    status = static_cast<uint8_t>(robinson_inverse<true>(
        first, second, parameters, shared_x, shared_y, &longitude, &latitude));
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    longitude = NAN;
    latitude = NAN;
  }
  out_x[row] = longitude;
  out_y[row] = latitude;
  status_out[row] = status;
}

template <uint32_t Method, uint32_t Direction, bool Sphere = false,
          typename Parameters>
cudaError_t launch_projection(cugeo_proj_device_io io,
                              const Parameters& parameters,
                              unsigned blocks, cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  sinu_robin_kernel<Method, Direction, Sphere, Parameters>
      <<<blocks, kThreads, 0, stream>>>(io, parameters);
  return cugeo_proj_cuda_launch_result();
}

cudaError_t launch_selected(cugeo_proj_device_io io,
                            const SinusoidalParameters& sinusoidal,
                            const RobinsonParameters& robinson,
                            uint32_t method, uint32_t direction,
                            unsigned blocks, cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (method == CUGEO_PROJ_CUDA_SINUSOIDAL) {
    if (direction == 1) {
      return launch_projection<CUGEO_PROJ_CUDA_SINUSOIDAL, 1>(
          io, sinusoidal, blocks, stream);
    }
    if (sinusoidal.es == 0.0) {
      const bool contiguous = !io.has_input_validity &&
                              sinusoidal.lam0 == 0.0 &&
                              sinusoidal.forward_lon_min == -180.0 &&
                              sinusoidal.forward_lon_max == 180.0 &&
                              sinusoidal.forward_lat_min == -90.0 &&
                              sinusoidal.forward_lat_max == 90.0 &&
                              io.x.offset_bytes == 0 &&
                              io.y.offset_bytes == 0 &&
                              io.out_x.offset_bytes == 0 &&
                              io.out_y.offset_bytes == 0 &&
                              io.status.offset_bytes == 0 &&
                              io.x.stride_bytes == sizeof(double) &&
                              io.y.stride_bytes == sizeof(double) &&
                              io.out_x.stride_bytes == sizeof(double) &&
                              io.out_y.stride_bytes == sizeof(double) &&
                              io.status.stride_bytes == sizeof(uint8_t);
      if (contiguous) {
        sinusoidal_sphere_inverse_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const double*>(io.x.data),
            static_cast<const double*>(io.y.data),
            static_cast<double*>(io.out_x.data),
            static_cast<double*>(io.out_y.data), io.status.data, io.x.count,
            SphericalSinusoidalParameters{
                sinusoidal.a,
                sinusoidal.inverse_a,
                sinusoidal.lam0,
                sinusoidal.x0,
                sinusoidal.y0,
                sinusoidal.forward_lon_min,
                sinusoidal.forward_lon_max,
                sinusoidal.forward_lat_min,
                sinusoidal.forward_lat_max,
                sinusoidal.inverse_x_min,
                sinusoidal.inverse_x_max,
                sinusoidal.inverse_y_min,
                sinusoidal.inverse_y_max,
            });
        return cugeo_proj_cuda_launch_result();
      }
      return launch_projection<CUGEO_PROJ_CUDA_SINUSOIDAL, 2, true>(
          io, sinusoidal, blocks, stream);
    }
    return launch_projection<CUGEO_PROJ_CUDA_SINUSOIDAL, 2>(
        io, sinusoidal, blocks, stream);
  }
  if (method == CUGEO_PROJ_CUDA_ROBINSON) {
    if (direction == 1) {
      return launch_projection<CUGEO_PROJ_CUDA_ROBINSON, 1>(
          io, robinson, blocks, stream);
    }
    const bool contiguous = !io.has_input_validity &&
                            io.x.stride_bytes == sizeof(double) &&
                            io.y.stride_bytes == sizeof(double) &&
                            io.out_x.stride_bytes == sizeof(double) &&
                            io.out_y.stride_bytes == sizeof(double) &&
                            io.status.stride_bytes == sizeof(uint8_t);
    const size_t inverse_block_count =
        io.x.count / kRobinsonInverseThreads +
        (io.x.count % kRobinsonInverseThreads != 0);
    const bool inverse_launch_supported =
        inverse_block_count <=
        static_cast<size_t>(std::numeric_limits<int>::max());
    const unsigned inverse_blocks = static_cast<unsigned>(inverse_block_count);
    if (contiguous && io.x.count <= 32) {
      const auto* x = reinterpret_cast<const double*>(
          static_cast<const char*>(io.x.data) + io.x.offset_bytes);
      const auto* y = reinterpret_cast<const double*>(
          static_cast<const char*>(io.y.data) + io.y.offset_bytes);
      auto* out_x = reinterpret_cast<double*>(
          static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
      auto* out_y = reinterpret_cast<double*>(
          static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
      auto* status = io.status.data + io.status.offset_bytes;
      robinson_inverse_constant_kernel<<<inverse_blocks,
                                          kRobinsonInverseThreads, 0,
                                          stream>>>(x, y, out_x, out_y, status,
                                                    io.x.count, robinson);
      return cugeo_proj_cuda_launch_result();
    }
    const bool canonical = inverse_launch_supported && contiguous &&
                           robinson.lam0 == 0.0 &&
                           robinson.forward_lon_min == -180.0 &&
                           robinson.forward_lon_max == 180.0 &&
                           robinson.forward_lat_min == -90.0 &&
                           robinson.forward_lat_max == 90.0;
    if (canonical) {
      const auto* x = reinterpret_cast<const double*>(
          static_cast<const char*>(io.x.data) + io.x.offset_bytes);
      const auto* y = reinterpret_cast<const double*>(
          static_cast<const char*>(io.y.data) + io.y.offset_bytes);
      auto* out_x = reinterpret_cast<double*>(
          static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
      auto* out_y = reinterpret_cast<double*>(
          static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
      auto* status = io.status.data + io.status.offset_bytes;
      robinson_inverse_contiguous_kernel<<<inverse_blocks,
                                            kRobinsonInverseThreads, 0,
                                            stream>>>(x, y, out_x, out_y,
                                                      status, io.x.count,
                                                      robinson);
      return cugeo_proj_cuda_launch_result();
    }
    return launch_projection<CUGEO_PROJ_CUDA_ROBINSON, 2>(io, robinson, blocks,
                                                        stream);
  }
  return cudaErrorInvalidValue;
}

SinusoidalParameters load_sinusoidal(const cugeo_proj_cuda_plan& plan) {
  SinusoidalParameters sinusoidal{};
  sinusoidal.a = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_SEMI_MAJOR_METRES];
  sinusoidal.inverse_a = 1.0 / plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_SEMI_MAJOR_METRES];
  sinusoidal.es = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_ECCENTRICITY_SQUARED];
  for (int index = 0; index < 8; ++index) {
    sinusoidal.coefficients[index] =
        plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_MERIDIONAL_COEFFICIENT_0 + index];
  }
  sinusoidal.meridional_pole = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_NORMALIZED_MERIDIONAL_POLE];
  sinusoidal.lam0 = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_CENTRAL_MERIDIAN_RADIANS];
  sinusoidal.x0 = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_FALSE_EASTING_METRES];
  sinusoidal.y0 = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_FALSE_NORTHING_METRES];
  sinusoidal.forward_lon_min = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_FORWARD_LONGITUDE_MIN_DEGREES];
  sinusoidal.forward_lon_max = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_FORWARD_LONGITUDE_MAX_DEGREES];
  sinusoidal.forward_lat_min = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_FORWARD_LATITUDE_MIN_DEGREES];
  sinusoidal.forward_lat_max = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_FORWARD_LATITUDE_MAX_DEGREES];
  sinusoidal.inverse_x_min = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_INVERSE_X_MIN_METRES];
  sinusoidal.inverse_x_max = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_INVERSE_X_MAX_METRES];
  sinusoidal.inverse_y_min = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_INVERSE_Y_MIN_METRES];
  sinusoidal.inverse_y_max = plan.parameters[CUGEO_PROJ_CUDA_SLOT_SINUSOIDAL_INVERSE_Y_MAX_METRES];
  return sinusoidal;
}

RobinsonParameters load_robinson(const cugeo_proj_cuda_plan& plan) {
  return RobinsonParameters{
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_RADIUS_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_CENTRAL_MERIDIAN_RADIANS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_FALSE_EASTING_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_FALSE_NORTHING_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_FORWARD_LONGITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_FORWARD_LONGITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_FORWARD_LATITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_FORWARD_LATITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_INVERSE_X_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_INVERSE_X_MAX_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_INVERSE_Y_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_ROBINSON_INVERSE_Y_MAX_METRES],
  };
}

}  // namespace

#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
extern "C" cudaError_t cugeo_proj_qualification_configure_sinu_robin(
    CugeoProjQualificationSolverRecord* records, uint32_t record_count,
    uint32_t forced_iteration_cap, cudaStream_t stream) {
  return cugeo_proj_qualification_configure_translation_unit(
      records, record_count, forced_iteration_cap, stream);
}
#endif

// Accepts a plan whose header and parameters the sinusoidal or Robinson launch
// can run; returns cudaErrorInvalidValue otherwise.
extern "C" cudaError_t cugeo_proj_validate_sinu_robin(const cugeo_proj_cuda_plan* plan) {
  if (plan == nullptr || plan->argument_layout_version != CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION ||
      (plan->direction != 1 && plan->direction != 2) ||
      (plan->method != CUGEO_PROJ_CUDA_SINUSOIDAL &&
       plan->method != CUGEO_PROJ_CUDA_ROBINSON)) {
    return cudaErrorInvalidValue;
  }
  const bool valid = plan->method == CUGEO_PROJ_CUDA_SINUSOIDAL
                         ? valid_parameters(load_sinusoidal(*plan))
                         : valid_parameters(load_robinson(*plan));
  return valid ? cudaSuccess : cudaErrorInvalidValue;
}

extern "C" cudaError_t cugeo_proj_launch_sinu_robin(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream) {
  SinusoidalParameters sinusoidal{};
  RobinsonParameters robinson{};
  if (plan->method == CUGEO_PROJ_CUDA_SINUSOIDAL) {
    sinusoidal = load_sinusoidal(*plan);
  } else {
    robinson = load_robinson(*plan);
  }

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

  cudaError_t result = launch_selected(io, sinusoidal, robinson, plan->method,
                                       plan->direction, blocks, stream);
  if (result != cudaSuccess) return result;
  if (io.has_output_validity) {
    CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
    cugeo_proj_validity_kernel<<<validity_blocks, kThreads, 0, stream>>>(io);
    result = cugeo_proj_cuda_launch_result();
  }
  return result;
}
