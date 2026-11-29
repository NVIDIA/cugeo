// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Equal-area projection constants, prepared parameters, host parameter
// validation, and row-domain helpers.
//
// The projection formulas are based on standard PROJ formulations.
// PROJ auth.cpp and projections/{aea,cea,laea}.cpp supply the selected
// operation's q ordering, authalic inverse, and polar-limit behavior.
// Modified for cugeo-proj's prepared parameters, strided buffers, validity,
// row-status, domain, in-place, checked-solver, and caller-stream contracts.
// Licensed under Apache-2.0 with PROJ's MIT terms; see
// THIRD_PARTY_NOTICES.md.
#pragma once

#include "../../common/qualification_telemetry.cuh"
#include "../../common/runtime.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHalfPi = 0.5 * kPi;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;
#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
constexpr uint32_t kTelemetryEqualAreaAuthalicInverse = 12;
#endif
constexpr unsigned kThreads = 256;

// These private method numbers follow the canonical projection-family order.
constexpr uint32_t kAlbersEqualArea = 6;
constexpr uint32_t kCylindricalEqualArea = 7;
constexpr uint32_t kLambertAzimuthalEqualArea = 8;

constexpr uint32_t kLaeaOblique = 0;
constexpr uint32_t kLaeaEquatorial = 1;
constexpr uint32_t kLaeaNorthPole = 2;
constexpr uint32_t kLaeaSouthPole = 3;

// Exact prepared constants for the registered EPSG:9191 operation. Hexadecimal
// literals preserve the bit patterns that lowering::equal_area::aea_constants
// produces from the canonical WGS84 and EPSG parameters.
constexpr double kNiwaA = 0x1.854a640000000p+22;
constexpr double kNiwaE = 0x1.4f21a3cdaaf9ap-4;
constexpr double kNiwaEs = 0x1.b6b90f1fe94f0p-8;
constexpr double kNiwaLam0 = 0x1.86f4291ecf2f4p+1;
constexpr double kNiwaN = -0x1.4428a15ce5003p-1;
constexpr double kNiwaC = 0x1.617f0080b39edp+0;
constexpr double kNiwaRho0 = -0x1.3181dabde8d8ep+0;
constexpr double kNiwaQp = 0x1.fedb2016f9db4p+0;

// Exact prepared constants for the registered WGS84 custom Albers profile.
constexpr double kCustomAeaLam0 = -0x1.acee9f37bebd6p+0;
constexpr double kCustomAeaN = 0x1.34afabf79b977p-1;
constexpr double kCustomAeaC = 0x1.5963fe5df2b67p+0;
constexpr double kCustomAeaRho0 = 0x1.8e84d3dfe341ep+0;
constexpr double kCustomAeaInverseA = 0x1.50b1cac0206bap-23;
constexpr double kCustomAeaInverseN = 0x1.a89cc724f230ap+0;
constexpr double kCustomAeaInverseE = 0x1.871b35ad1ef4dp+3;
constexpr double kCustomAeaInverseTwoOneMinusEs =
    0x1.01b9adfe197ddp-1;

// Low parts of the exact WGS84, latitude-of-origin 35-degree LAEA setup.
// The high parts are produced by lowering::equal_area and stored in p14/p15.
constexpr double kCustomObliqueLaeaRq = 0x1.ff6d7b1484866p-1;
constexpr double kCustomObliqueLaeaPreparedRq = 0x1.ff6d7b1484868p-1;
constexpr double kCustomObliqueLaeaRqLow = 0x1.b38344a70b006p-57;
constexpr double kCustomObliqueLaeaD = 0x1.00314988d8482p+0;
constexpr double kCustomObliqueLaeaDLow = 0x1.62ac7b0e110d3p-54;
constexpr double kCustomObliqueLaeaLam0 = 0x1.657184ae74487p-3;
constexpr double kCustomObliqueLaeaPhi0 = 0x1.38c35418a5bf6p-1;
constexpr double kExactDegreesToRadiansLow = 0x1.5c1d8becdd291p-62;
constexpr double kExactWgs84Qp = 0x1.fedb2016f9db0p+0;
constexpr double kExactWgs84QpLow = 0x1.aefe8ccf5a065p-54;
constexpr double kExactCustomObliqueLaeaBeta0 = 0x1.37afb5e769c1ep-1;
constexpr double kExactCustomObliqueLaeaSinBeta0 = 0x1.24c9df2283071p-1;
constexpr double kExactCustomObliqueLaeaCosBeta0 = 0x1.a405bf492b773p-1;
constexpr double kPreparedCustomObliqueLaeaBeta0 = 0x1.37afb5e769c1fp-1;
constexpr double kPreparedCustomObliqueLaeaSinBeta0 = 0x1.24c9df2283072p-1;
constexpr double kPreparedCustomObliqueLaeaCosBeta0 = 0x1.a405bf492b772p-1;
constexpr double kWgs84A = 0x1.854a640000000p+22;

// Exact prepared constants for EPSG:6933 (WGS 84 / NSIDC EASE-Grid 2.0
// Global). The ellipsoid and qp are shared with the WGS84 Albers profiles.
constexpr double kEpsg6933K0 = 0x1.bbc6c993a546cp-1;

// cugeo_proj_cuda_plan::parameters layout version 2 for methods 6, 7, and 8:
//
//   0  a                         semi-major axis, metres
//   1  e                         eccentricity
//   2  es                        eccentricity squared
//   3  lam0                      central meridian, radians
//   4  x0                        false easting, metres
//   5  y0                        false northing, metres
//   6  forward_lon_min           input longitude lower bound, degrees
//   7  forward_lon_max           input longitude upper bound, degrees
//   8  forward_lat_min           input latitude lower bound, degrees
//   9  forward_lat_max           input latitude upper bound, degrees
//  10  inverse_x_min             input easting lower bound, metres
//  11  inverse_x_max             input easting upper bound, metres
//  12  inverse_y_min             input northing lower bound, metres
//  13  inverse_y_max             input northing upper bound, metres
//
// AEA method 6:
//  14  n                         cone constant
//  15  C                         authalic cone constant
//  16  rho0                      normalized origin radius
//  17  qp                        authalic q at the north pole
//  18  excluded_lon_upper        optional open-gap upper bound, degrees
//  19  excluded_lon_lower        optional open-gap lower bound, degrees
//
// CEA method 7:
//  14  qp                        authalic q at the north pole
//  15  k0                        standard-parallel scale
//
// LAEA method 8:
//  14  Rq                        normalized authalic radius
//  15  D                         ellipsoidal axis adjustment
//  16  qp                        authalic q at the north pole
//  17  sin_beta0                 sine of authalic origin latitude
//  18  cos_beta0                 cosine of authalic origin latitude
//  19  phi0                      geodetic origin latitude, radians
//  20  beta0                     authalic origin latitude, radians
//      plan.variant              exact LAEA mode (0..3 above)
//
// Axis and unit normalization are separate prepared stages. This kernel uses
// longitude-latitude degrees on the geographic side and metres on the
// projected side.
struct EqualAreaParameters {
  double a;
  double e;
  double es;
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
  double p14;
  double p15;
  double p16;
  double p17;
  double p18;
  double p19;
  double p20;
  // Host-derived launch constants; these do not consume plan parameter slots.
  double inverse_a;
  double inverse_e;
  double inverse_two_one_minus_es;
  double inverse_p14;
  double inverse_p15;
  double authalic_latitude_coefficient_0;
  double authalic_latitude_coefficient_1;
  double authalic_latitude_coefficient_2;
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

__host__ inline bool nearly_equal(double first, double second,
                                  double ulps = 16.0) {
  const double scale = std::max(1.0, std::max(std::fabs(first), std::fabs(second)));
  return std::fabs(first - second) <= ulps * DBL_EPSILON * scale;
}

__host__ double host_authalic_q(double sine, double e, double es) {
  if (e == 0.0) return 2.0 * sine;
  const double e_sine = e * sine;
  return (1.0 - es) *
         (sine / (1.0 - e_sine * e_sine) -
          0.5 * std::log((1.0 - e_sine) / (1.0 + e_sine)) / e);
}

__host__ bool valid_common_parameters(const EqualAreaParameters& p) {
  if (!finite(p.a) || p.a <= 0.0 || !finite(p.e) || p.e < 0.0 ||
      p.e >= 1.0 || !finite(p.es) || p.es < 0.0 || p.es >= 1.0 ||
      !nearly_equal(p.es, p.e * p.e) || !finite(p.lam0) ||
      !finite(p.x0) || !finite(p.y0) ||
      !ordered_finite(p.forward_lon_min, p.forward_lon_max) ||
      !ordered_finite(p.forward_lat_min, p.forward_lat_max) ||
      p.forward_lat_min < -90.0 || p.forward_lat_max > 90.0 ||
      !ordered_finite(p.inverse_x_min, p.inverse_x_max) ||
      !ordered_finite(p.inverse_y_min, p.inverse_y_max)) {
    return false;
  }
  return true;
}

__host__ bool valid_parameters(const EqualAreaParameters& p, uint32_t method,
                               uint32_t mode) {
  if (!valid_common_parameters(p)) return false;

  const double expected_qp = host_authalic_q(1.0, p.e, p.es);
  if (method == kAlbersEqualArea) {
    const double n = p.p14;
    const double C = p.p15;
    const double qp = p.p17;
    if (!finite(n) || n == 0.0 || !finite(C) || !finite(p.p16) ||
        !finite(qp) || qp <= 0.0 || !nearly_equal(qp, expected_qp)) {
      return false;
    }
    if ((p.p18 != 0.0 || p.p19 != 0.0) &&
        (!finite(p.p18) || !finite(p.p19) || p.p18 >= p.p19 ||
         p.p18 < p.forward_lon_min || p.p19 > p.forward_lon_max)) {
      return false;
    }
    const double north_radicand = C - n * qp;
    const double south_radicand = C + n * qp;
    const double scale = std::max(1.0, std::max(std::fabs(C), std::fabs(n * qp)));
    const double roundoff = 16.0 * DBL_EPSILON * scale;
    return north_radicand >= -roundoff && south_radicand >= -roundoff;
  }
  if (method == kCylindricalEqualArea) {
    return finite(p.p14) && p.p14 > 0.0 &&
           nearly_equal(p.p14, expected_qp) && finite(p.p15) && p.p15 > 0.0;
  }
  if (method != kLambertAzimuthalEqualArea || mode > kLaeaSouthPole) {
    return false;
  }

  const double Rq = p.p14;
  const double D = p.p15;
  const double qp = p.p16;
  const double sin_beta0 = p.p17;
  const double cos_beta0 = p.p18;
  const double phi0 = p.p19;
  const double beta0 = p.p20;
  const double expected_beta0 =
      std::asin(host_authalic_q(std::sin(phi0), p.e, p.es) / expected_qp);
  if (!finite(Rq) || Rq <= 0.0 || !finite(D) || D <= 0.0 || !finite(qp) ||
      qp <= 0.0 || !nearly_equal(qp, expected_qp) ||
      !nearly_equal(Rq * Rq, 0.5 * qp) || !finite(sin_beta0) ||
      !finite(cos_beta0) || !finite(phi0) || std::fabs(phi0) > kHalfPi ||
      !finite(beta0) || std::fabs(beta0) > kHalfPi ||
      !nearly_equal(beta0, expected_beta0) ||
      !nearly_equal(sin_beta0, std::sin(beta0)) ||
      !nearly_equal(cos_beta0, std::cos(beta0)) ||
      !nearly_equal(sin_beta0 * sin_beta0 + cos_beta0 * cos_beta0, 1.0)) {
    return false;
  }
  if (mode == kLaeaEquatorial) return phi0 == 0.0 && beta0 == 0.0;
  if (mode == kLaeaNorthPole) {
    return phi0 == kHalfPi && D == 1.0;
  }
  if (mode == kLaeaSouthPole) {
    return phi0 == -kHalfPi && D == 1.0;
  }
  return phi0 != 0.0 && std::fabs(phi0) != kHalfPi;
}

__device__ __forceinline__ bool geographic_domain(
    double lon, double lat, const EqualAreaParameters& p) {
  return isfinite(lon) && isfinite(lat) && lon >= p.forward_lon_min &&
         lon <= p.forward_lon_max && lat >= p.forward_lat_min &&
         lat <= p.forward_lat_max;
}

__device__ __forceinline__ bool projected_domain(
    double x, double y, const EqualAreaParameters& p) {
  return isfinite(x) && isfinite(y) && x >= p.inverse_x_min &&
         x <= p.inverse_x_max && y >= p.inverse_y_min &&
         y <= p.inverse_y_max;
}

__device__ __forceinline__ double normalized_delta_longitude(double lon,
                                                               double lam0) {
  double delta = lon * kDegreesToRadians - lam0;
  // Every caller has already admitted a finite longitude in its registered
  // interval, and every registered central meridian lies in [-pi, pi], so the
  // unreduced difference is in [-2pi, 2pi]. Adjust at most one turn without
  // the general-purpose fmod reduction. Exact +/-pi endpoints remain
  // unchanged, and profiles that do not cross the cut retain a short path.
  if (delta < -kPi) {
    delta += kTwoPi;
  } else if (delta > kPi) {
    delta -= kTwoPi;
  }
  return delta;
}

__device__ __forceinline__ double represented_longitude(
    double lam, const EqualAreaParameters& p) {
  const double unwrapped = lam + p.lam0;
  double wrapped = unwrapped - kTwoPi * rint(unwrapped / kTwoPi);
  double lon = wrapped * kRadiansToDegrees;
  if (fabs(fabs(unwrapped) - kPi) <= 4.0 * DBL_EPSILON * kPi) {
    lon = copysign(180.0, unwrapped);
  }
  if (p.forward_lon_min == -180.0 && p.forward_lon_max == 180.0) {
    return lon;
  }
  const double midpoint =
      p.forward_lon_min + 0.5 * (p.forward_lon_max - p.forward_lon_min);
  lon += 360.0 * rint((midpoint - lon) / 360.0);
  return lon;
}

__device__ __forceinline__ double snap_geographic_boundary(
    double value, double lower, double upper) {
  const double scale = fmax(1.0, fmax(fabs(lower), fabs(upper)));
  const double tolerance = 16.0 * DBL_EPSILON * scale;
  if (value < lower && lower - value <= tolerance) return lower;
  if (value > upper && value - upper <= tolerance) return upper;
  return value;
}

}  // namespace
