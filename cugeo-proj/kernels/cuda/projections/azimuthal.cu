// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native fp64 spherical Orthographic, Gnomonic, and Azimuthal Equidistant.
//
// The projection formulas are the published spherical definitions (Snyder, Map
// Projections: A Working Manual); no PROJ code is used. Prepared parameters,
// strict spherical setup, strided buffers, validity, row statuses, repaired
// projection domains, exact in-place execution, and caller-owned streams are
// cugeo-proj's.
// Boundary semantics were reviewed against PROJ 9.4.0
// src/projections/{ortho,gnom,aeqd}.cpp.

#include "../common/runtime.cuh"

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;
constexpr double kOrthographicMinimumCosC = -1.0e-10;
// These setup-independent bands are the largest closed domains retained by
// hard-case fp64/PROJ qualification at terrestrial scale. They exclude the
// ill-conditioned horizon, antipode, and inverse poles rather than returning
// OK rows which cannot meet the one-micrometre contract.
constexpr double kGnomonicMinimumCosC =
    0.099833416646828152306814198410622027;  // sin(0.1)
constexpr double kAeqdAntipodeMarginRadians = 0.08;
constexpr double kAeqdMinimumCosC =
    -0.996801706302619445778342195670455694;  // -cos(0.08)
constexpr double kOrthographicMinimumCosPhiSquared =
    3.0461711048092607e-06;  // sin(0.1 degrees)^2
constexpr double kGnomonicMinimumCosPhiSquared =
    6.8538762866036527e-06;  // sin(0.15 degrees)^2
constexpr double kAeqdMinimumCosPhiSquared =
    9.8695719314350745e-06;  // sin(0.18 degrees)^2
constexpr double kAeqdMinimumPolarRho =
    0.00314159265358979323846264338327950288;  // 0.18 degrees
constexpr double kAeqdMaximumAbsSinPhi =
    0.999995065201858213;  // cos(0.18 degrees)
// Exclude the final 2.5e-7 of the unit disk. At the exact 2e-7 candidate the
// hardest sampled inverse was only 4.5e-9 m below budget, so the retained
// boundary includes an explicit rounding margin.
constexpr double kOrthographicMaximumRho = 0.99999975;
constexpr double kGnomonicMaximumRho =
    9.96664442325923785979411268927052617;  // cot(0.1)
constexpr double kAeqdMaximumRho = kPi - kAeqdAntipodeMarginRadians;
// Exact constants for the registered authalic-sphere AEQD profiles. Hexadecimal
// literals make the host dispatch predicate and device arithmetic agree bit for
// bit with the prepared binary64 values of lowering::azimuthal.
constexpr double kAuthalicSphereRadius = 0x1.84dafcb942b14p+22;
constexpr double kAuthalicSphereInverseRadius = 0x1.511240763dec5p-23;
constexpr double kAuthalicSphereAeqdRadialLimit = 0x1.29a114c7f40f8p+24;
constexpr double kObliqueSinPhi0 = 0x1.b0c2d77379853p-2;
constexpr double kObliqueCosPhi0 = 0x1.d0079302dd767p-1;
constexpr double kObliqueLam0 = -0x1.921fb54442d18p+0;
// PROJ's spherical polar forward evaluates cos(+-pi/2) as a tiny nonzero,
// placing the natural origin about 0.4 nm from the false origin. This closed
// normalized coincidence disk maps to the exact origin and contributes at
// most 64 nm at terrestrial radii, safely within the one-micrometre contract.
constexpr double kCenterToleranceSquared = 1.0e-28;
constexpr unsigned kThreads = 256;

// Private method IDs follow the registry family inventory:
//
//   10  Orthographic, EPSG method 9840, explicit spherical profile
//   11  Gnomonic, no EPSG method code, explicit spherical profile
//   12  Azimuthal Equidistant, EPSG method 1125, explicit spherical profile
constexpr uint32_t kOrthographicMethod = 10;
constexpr uint32_t kGnomonicMethod = 11;
constexpr uint32_t kAzimuthalEquidistantMethod = 12;
static_assert(kOrthographicMethod == CUGEO_PROJ_CUDA_ORTHOGRAPHIC);
static_assert(kGnomonicMethod == CUGEO_PROJ_CUDA_GNOMONIC);
static_assert(kAzimuthalEquidistantMethod ==
              CUGEO_PROJ_CUDA_AZIMUTHAL_EQUIDISTANT);

// cugeo_proj_cuda_plan::parameters layout version 2 for methods 10, 11, and 12:
//
//   0  a                         spherical radius, metres
//   1  sin_phi0                  sin(latitude of natural origin)
//   2  cos_phi0                  cos(latitude of natural origin)
//   3  lam0                      longitude of natural origin, radians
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
//  14  eccentricity_squared      must be exactly zero (including -0.0)
//  15  inverse_a                  prepared reciprocal spherical radius, 1/metre
//  16  forward_min_cos_c          qualified central-angle cosine boundary
//  17  inverse_min_cos_phi_sq      qualified inverse pole boundary
//  18  inverse_max_rho            qualified normalized radial boundary
//
// Slots 19..47 are reserved. Axis and unit normalization are separate prepared
// stages, so geographic ordinates here are longitude-latitude degrees and
// projected ordinates are easting-northing metres. Orthographic and AEQD
// deliberately reject ellipsoidal profiles even though some upstream setup
// paths historically passed an ellipsoid's semi-major axis to spherical math.
struct AzimuthalParameters {
  double a;
  double sin_phi0;
  double cos_phi0;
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
  double eccentricity_squared;
  double inverse_a;
  double forward_min_cos_c;
  double inverse_min_cos_phi_squared;
  double inverse_max_rho;
};

enum class RowResult : uint8_t {
  kOk = CUGEO_PROJ_ROW_OK,
  kOutOfDomain = CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
  kOutsideLimits = CUGEO_PROJ_ROW_OUTSIDE_LIMITS,
  kNumericalFailure = CUGEO_PROJ_ROW_NUMERICAL_FAILURE,
};

__host__ inline bool finite(double value) { return std::isfinite(value); }

// PROJ's tolerances: EPS10 of ortho, gnom and aeqd, and aeqd's antipode TOL.
constexpr double kProjEps10 = 1.0e-10;
constexpr double kProjAeqdAntipodeTolerance = 1.0e-14;

// The status of a forward row whose central-angle cosine lies below the
// qualified cap: PROJ's own rejection where its test holds (ortho's
// cos(c) < -EPS10, gnom's cos(c) <= EPS10, the aeqd antipode), the
// implementation limit otherwise. Host domains apply the same rule.
template <uint32_t Method>
__device__ __forceinline__ RowResult forward_cap_status(double cos_c,
                                                        bool polar) {
  bool rejected;
  if constexpr (Method == kOrthographicMethod) {
    rejected = true;
  } else if constexpr (Method == kGnomonicMethod) {
    rejected = cos_c <= kProjEps10;
  } else {
    rejected = polar ? cos_c <= -1.0 : cos_c + 1.0 < kProjAeqdAntipodeTolerance;
  }
  return rejected ? RowResult::kOutOfDomain : RowResult::kOutsideLimits;
}

// The status of an inverse row beyond the qualified radius `rho` (in sphere
// radii): PROJ's own rejection beyond ortho's unit disk or aeqd's pi, each
// with EPS10; the implementation limit otherwise, and always for gnom, whose
// inverse PROJ evaluates at any radius.
template <uint32_t Method>
__device__ __forceinline__ RowResult inverse_radius_status(double rho) {
  bool rejected;
  if constexpr (Method == kOrthographicMethod) {
    rejected = rho - 1.0 > kProjEps10;
  } else if constexpr (Method == kGnomonicMethod) {
    rejected = false;
  } else {
    rejected = rho - kPi > kProjEps10;
  }
  return rejected ? RowResult::kOutOfDomain : RowResult::kOutsideLimits;
}

__host__ inline bool ordered_finite(double lower, double upper) {
  return finite(lower) && finite(upper) && lower <= upper;
}

__host__ inline bool close(double actual, double expected) {
  return finite(actual) &&
         std::abs(actual - expected) <=
             64.0 * DBL_EPSILON * std::fmax(1.0, std::abs(expected));
}

__host__ bool valid_parameters(const AzimuthalParameters& p,
                               uint32_t method) {
  if (method != kOrthographicMethod && method != kGnomonicMethod &&
      method != kAzimuthalEquidistantMethod) {
    return false;
  }
  if (!finite(p.a) || p.a <= 0.0 || !finite(p.sin_phi0) ||
      !finite(p.cos_phi0) || p.sin_phi0 < -1.0 || p.sin_phi0 > 1.0 ||
      p.cos_phi0 < 0.0 || p.cos_phi0 > 1.0 || !finite(p.lam0) ||
      p.lam0 < -kPi || p.lam0 > kPi || !finite(p.x0) || !finite(p.y0) ||
      !ordered_finite(p.forward_lon_min, p.forward_lon_max) ||
      !ordered_finite(p.forward_lat_min, p.forward_lat_max) ||
      p.forward_lat_min < -90.0 || p.forward_lat_max > 90.0 ||
      !ordered_finite(p.inverse_x_min, p.inverse_x_max) ||
      !ordered_finite(p.inverse_y_min, p.inverse_y_max) ||
      p.x0 < p.inverse_x_min || p.x0 > p.inverse_x_max ||
      p.y0 < p.inverse_y_min || p.y0 > p.inverse_y_max ||
      p.eccentricity_squared != 0.0 || !finite(p.inverse_a) ||
      p.inverse_a <= 0.0 ||
      std::abs(std::fma(p.a, p.inverse_a, -1.0)) > 64.0 * DBL_EPSILON ||
      !finite(p.forward_min_cos_c) ||
      !finite(p.inverse_min_cos_phi_squared) ||
      p.inverse_min_cos_phi_squared <= 0.0 ||
      p.inverse_min_cos_phi_squared >= 1.0 || !finite(p.inverse_max_rho) ||
      p.inverse_max_rho <= 0.0) {
    return false;
  }
  const bool qualified_thresholds =
      (method == kOrthographicMethod &&
       close(p.forward_min_cos_c, kOrthographicMinimumCosC) &&
       close(p.inverse_min_cos_phi_squared,
             kOrthographicMinimumCosPhiSquared) &&
       close(p.inverse_max_rho, kOrthographicMaximumRho)) ||
      (method == kGnomonicMethod &&
       close(p.forward_min_cos_c, kGnomonicMinimumCosC) &&
       close(p.inverse_min_cos_phi_squared,
             kGnomonicMinimumCosPhiSquared) &&
       close(p.inverse_max_rho, kGnomonicMaximumRho)) ||
      (method == kAzimuthalEquidistantMethod &&
       close(p.forward_min_cos_c, kAeqdMinimumCosC) &&
       close(p.inverse_min_cos_phi_squared,
             kAeqdMinimumCosPhiSquared) &&
       close(p.inverse_max_rho, kAeqdMaximumRho));
  if (!qualified_thresholds) return false;
  const double origin_norm =
      std::fma(p.sin_phi0, p.sin_phi0, p.cos_phi0 * p.cos_phi0);
  return finite(origin_norm) &&
         std::abs(origin_norm - 1.0) <= 64.0 * DBL_EPSILON;
}

__device__ __forceinline__ bool geographic_domain(
    double lon, double lat, const AzimuthalParameters& p) {
  return lon >= p.forward_lon_min && lon <= p.forward_lon_max &&
         lat >= p.forward_lat_min && lat <= p.forward_lat_max;
}

template <bool CanonicalProfile>
__device__ __forceinline__ bool projected_rectangle(
    double x, double y, const AzimuthalParameters& p) {
  if constexpr (CanonicalProfile) return true;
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

__device__ __forceinline__ double represented_longitude(
    double lam, const AzimuthalParameters& p) {
  const double unwrapped = lam + p.lam0;
  double wrapped = unwrapped;
  wrapped -= kTwoPi * rint(wrapped / kTwoPi);
  double lon = wrapped * kRadiansToDegrees;
  if (fabs(fabs(unwrapped) - kPi) <= 4.0 * DBL_EPSILON) {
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
  const double tolerance = 64.0 * DBL_EPSILON * scale;
  if (value < lower && lower - value <= tolerance) return lower;
  if (value > upper && value - upper <= tolerance) return upper;
  return value;
}

__device__ __forceinline__ bool checked_unit_argument(double value,
                                                       double* clamped) {
  if (!isfinite(value)) return false;
  constexpr double kTolerance = 64.0 * DBL_EPSILON;
  if (value < -1.0 - kTolerance || value > 1.0 + kTolerance) return false;
  *clamped = fmin(1.0, fmax(-1.0, value));
  return true;
}

template <bool CanonicalProfile>
__device__ __forceinline__ RowResult finish_geographic(
    double lam, double phi, const AzimuthalParameters& p, double* out_lon,
    double* out_lat) {
  double lon = represented_longitude(lam, p);
  double lat = phi * kRadiansToDegrees;
  // The overwhelmingly common full-world profile is already range-preserving:
  // represented_longitude returns [-180, 180] and asin returns [-90, 90].
  // Keep custom longitude representations and clipped geographic profiles on
  // the general boundary-snap path below.
  if constexpr (CanonicalProfile) {
    *out_lon = lon;
    *out_lat = lat;
    return RowResult::kOk;
  }
  if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
  lon = snap_geographic_boundary(lon, p.forward_lon_min, p.forward_lon_max);
  lat = snap_geographic_boundary(lat, p.forward_lat_min, p.forward_lat_max);
  if (!geographic_domain(lon, lat, p)) return RowResult::kOutsideLimits;
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

template <uint32_t Method>
__device__ __forceinline__ RowResult forward_row(
    double lon, double lat, const AzimuthalParameters& p, double* out_x,
    double* out_y) {
  if (!geographic_domain(lon, lat, p)) return static_cast<RowResult>(
        cugeo_proj_geographic_bound_status(lon, lat));

  const double lam = normalized_delta_longitude(lon, p.lam0);
  const double phi = lat * kDegreesToRadians;
  double sin_phi, cos_phi;
  sincos(phi, &sin_phi, &cos_phi);
  double sin_lam, cos_lam;
  sincos(lam, &sin_lam, &cos_lam);

  const double cos_phi_cos_lam = cos_phi * cos_lam;
  double cos_c = fma(p.sin_phi0, sin_phi, p.cos_phi0 * cos_phi_cos_lam);
  const double x_basis = cos_phi * sin_lam;
  const double y_basis =
      fma(p.cos_phi0, sin_phi, -p.sin_phi0 * cos_phi_cos_lam);

  double x;
  double y;
  if constexpr (Method == kOrthographicMethod) {
    // Match PROJ's EPS10 cushion at the geometric horizon while rejecting the
    // rear hemisphere instead of returning mirrored finite coordinates.
    if (cos_c < p.forward_min_cos_c) {
      return forward_cap_status<Method>(cos_c, false);
    }
    x = fma(p.a, x_basis, p.x0);
    y = fma(p.a, y_basis, p.y0);
  } else if constexpr (Method == kGnomonicMethod) {
    // The qualified threshold excludes the horizon band in which projected
    // fp64 error is amplified beyond one micrometre.
    if (cos_c < p.forward_min_cos_c)
      return forward_cap_status<Method>(cos_c, false);
    const double scale = p.a / cos_c;
    x = fma(scale, x_basis, p.x0);
    y = fma(scale, y_basis, p.y0);
  } else {
    if (!checked_unit_argument(cos_c, &cos_c)) {
      return RowResult::kNumericalFailure;
    }
    if (cos_c < p.forward_min_cos_c) {
      return forward_cap_status<Method>(
          cos_c, p.cos_phi0 == 0.0 && fabs(p.sin_phi0) == 1.0);
    }
    // The center is well-conditioned with k=1. Handle that coincidence before
    // dividing by sin(c); the qualified cosine threshold above rejects the
    // non-unique antipodal band and fixes the upstream infinity/NaN path.
    const double endpoint_distance = fabs(fabs(cos_c) - 1.0);
    double k = 1.0;
    if (endpoint_distance >= 1.0e-14) {
      const double c = acos(cos_c);
      const double sin_c = sin(c);
      if (!isfinite(c) || !isfinite(sin_c) || sin_c == 0.0) {
        return RowResult::kNumericalFailure;
      }
      k = c / sin_c;
    }
    const double scale = p.a * k;
    x = fma(scale, x_basis, p.x0);
    y = fma(scale, y_basis, p.y0);
  }

  if (!isfinite(x) || !isfinite(y)) return RowResult::kNumericalFailure;
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

__device__ __forceinline__ bool physical_radial_domain(double dx, double dy,
                                                        double limit) {
  const double major = fmax(fabs(dx), fabs(dy));
  const double minor = fmin(fabs(dx), fabs(dy));
  if (!(major <= limit)) return false;
  if (major == 0.0) return true;

  const double minor_squared = __dmul_rn(minor, minor);
  const double sum = fma(major, major, minor_squared);
  const double limit_squared = __dmul_rn(limit, limit);
  const double ambiguity = 32.0 * DBL_EPSILON * limit_squared;
  if (sum < limit_squared - ambiguity) return true;
  if (sum > limit_squared + ambiguity) return false;

  // Correct the rounded sqrt with the product and sum residuals. CUDA's
  // device hypot can differ by one ULP from the canonical compensated result
  // at a rotated public boundary, which changes the contracted row status.
  double root = sqrt(sum);
  const double root_squared = __dmul_rn(root, root);
  const double major_squared = __dmul_rn(major, major);
  const double correction = __dsub_rn(
      __dadd_rn(fma(-minor, minor, __dsub_rn(root_squared, major_squared)),
                fma(root, root, -root_squared)),
      fma(major, major, -major_squared));
  root = __dsub_rn(
      root, __ddiv_rn(correction, __dmul_rn(2.0, root)));
  return root <= limit;
}

template <bool Oblique>
__device__ __forceinline__ RowResult finish_exact_aeqd_geographic(
    double lam, double phi, double* out_lon, double* out_lat) {
  constexpr double lam0 = Oblique ? kObliqueLam0 : 0.0;
  const double unwrapped = lam + lam0;
  double wrapped = unwrapped;
  wrapped -= kTwoPi * rint(wrapped / kTwoPi);
  double lon = wrapped * kRadiansToDegrees;
  if (fabs(fabs(unwrapped) - kPi) <= 4.0 * DBL_EPSILON) {
    lon = copysign(180.0, unwrapped);
  }
  *out_lon = lon;
  *out_lat = phi * kRadiansToDegrees;
  return RowResult::kOk;
}

template <bool Oblique>
__device__ __forceinline__ RowResult exact_aeqd_forward(
    double lon, double lat, double* out_x, double* out_y) {
  if (lon < -180.0 || lon > 180.0 || lat < -90.0 || lat > 90.0) {
    return static_cast<RowResult>(cugeo_proj_geographic_bound_status(lon, lat));
  }

  constexpr double sin_phi0 = Oblique ? kObliqueSinPhi0 : 0.0;
  constexpr double cos_phi0 = Oblique ? kObliqueCosPhi0 : 1.0;
  constexpr double lam0 = Oblique ? kObliqueLam0 : 0.0;
  double lam = lon * kDegreesToRadians - lam0;
  if constexpr (Oblique) {
    // The exact registered center is -90 degrees and the public longitude
    // interval is [-180, 180], so lam is confined to [-pi/2, 3pi/2]. Avoid
    // the general fmod reduction for the upper quarter of that interval. Keep
    // the same add/remainder/subtract rounding order as the generic path.
    if (lam > kPi) lam = ((lam + kPi) - kTwoPi) - kPi;
  }
  const double phi = lat * kDegreesToRadians;
  double sin_phi, cos_phi;
  sincos(phi, &sin_phi, &cos_phi);
  double sin_lam, cos_lam;
  sincos(lam, &sin_lam, &cos_lam);

  const double cos_phi_cos_lam = cos_phi * cos_lam;
  const double raw_cos_c =
      fma(sin_phi0, sin_phi, cos_phi0 * cos_phi_cos_lam);
  const double cos_c = fmin(1.0, fmax(-1.0, raw_cos_c));
  if (cos_c < kAeqdMinimumCosC) {
    return forward_cap_status<kAzimuthalEquidistantMethod>(cos_c, false);
  }

  const double x_basis = cos_phi * sin_lam;
  const double y_basis =
      fma(cos_phi0, sin_phi, -sin_phi0 * cos_phi_cos_lam);
  const double endpoint_distance = fabs(fabs(cos_c) - 1.0);
  double k = 1.0;
  if (endpoint_distance >= 1.0e-14) {
    const double c = acos(cos_c);
    const double sin_c = sin(c);
    k = c / sin_c;
  }
  const double scale = kAuthalicSphereRadius * k;
  const double x = fma(scale, x_basis, 0.0);
  const double y = fma(scale, y_basis, 0.0);
  *out_x = x;
  *out_y = y;
  return RowResult::kOk;
}

template <bool Oblique>
__device__ __forceinline__ RowResult exact_aeqd_inverse(
    double x, double y, double* out_lon, double* out_lat) {
  constexpr double sin_phi0 = Oblique ? kObliqueSinPhi0 : 0.0;
  constexpr double cos_phi0 = Oblique ? kObliqueCosPhi0 : 1.0;
  constexpr double radial_limit_squared =
      kAuthalicSphereAeqdRadialLimit * kAuthalicSphereAeqdRadialLimit;
  constexpr double radial_ambiguity =
      32.0 * DBL_EPSILON * radial_limit_squared;
  // Finite exact-profile coordinates cannot overflow below the public radial
  // limit. Use one fixed-order squared test for the clear interior/exterior,
  // and retain the canonical compensated predicate throughout its ambiguity
  // band so the inclusive rotated-boundary transition remains unchanged.
  const double physical_rho_squared = fma(x, x, y * y);
  if (physical_rho_squared > radial_limit_squared + radial_ambiguity ||
      (!(physical_rho_squared < radial_limit_squared - radial_ambiguity) &&
       !physical_radial_domain(x, y, kAuthalicSphereAeqdRadialLimit))) {
    return inverse_radius_status<kAzimuthalEquidistantMethod>(
        sqrt(physical_rho_squared) * kAuthalicSphereInverseRadius);
  }

  const double cx = x * kAuthalicSphereInverseRadius;
  const double cy = y * kAuthalicSphereInverseRadius;
  const double rho_squared = fma(cx, cx, cy * cy);
  const bool at_center = rho_squared <= kCenterToleranceSquared;
  const double rho = sqrt(rho_squared);
  double sin_c, cos_c;
  sincos(rho, &sin_c, &cos_c);
  const double safe_rho = fmax(rho, 1.0e-30);
  const double radial_y = cy * sin_c;
  double phi_argument =
      fma(cos_c, sin_phi0, radial_y * cos_phi0 / safe_rho);
  const double lam_numerator = cx * sin_c;
  const double lam_denominator =
      fma(safe_rho * cos_c, cos_phi0, -radial_y * sin_phi0);
  double lam = atan2(lam_numerator, lam_denominator);
  phi_argument = at_center ? sin_phi0 : phi_argument;
  lam = at_center ? 0.0 : lam;
  // The pole exclusions are cugeo-proj's: PROJ inverts those rows.
  if (fabs(phi_argument) > kAeqdMaximumAbsSinPhi) {
    return RowResult::kOutsideLimits;
  }
  const double phi = asin(fmin(1.0, fmax(-1.0, phi_argument)));
  return finish_exact_aeqd_geographic<Oblique>(lam, phi, out_lon, out_lat);
}

template <uint32_t Method, bool CanonicalProfile, int PolarOrigin = 0>
__device__ __forceinline__ RowResult inverse_row(
    double x, double y, const AzimuthalParameters& p, double* out_lon,
    double* out_lat) {
  const double dx = x - p.x0;
  const double dy = y - p.y0;
  const double cx = dx * p.inverse_a;
  const double cy = dy * p.inverse_a;
  const double center_rho_squared = fma(cx, cx, cy * cy);
  const bool inside_rectangle = projected_rectangle<CanonicalProfile>(x, y, p);
  if (!inside_rectangle || !isfinite(cx) || !isfinite(cy) ||
      !physical_radial_domain(dx, dy, p.a * p.inverse_max_rho)) {
    // A row outside the rectangle prefilter is classified by the radius too,
    // so PROJ's rejection is not masked.
    return isfinite(center_rho_squared) &&
                   !physical_radial_domain(dx, dy, p.a * p.inverse_max_rho)
               ? inverse_radius_status<Method>(sqrt(center_rho_squared))
               : RowResult::kOutsideLimits;
  }
  const bool at_center = center_rho_squared <= kCenterToleranceSquared;
  if constexpr (Method != kAzimuthalEquidistantMethod || PolarOrigin != 0) {
    if (at_center) {
      return finish_geographic<CanonicalProfile>(
          0.0, atan2(p.sin_phi0, p.cos_phi0), p, out_lon, out_lat);
    }
  }

  double phi_argument;
  double lam;
  double pole_horizontal_squared;
  double pole_scale_squared = 1.0;
  if constexpr (Method == kOrthographicMethod) {
    // Evaluate 1-x^2-y^2 without first rounding rho^2. This preserves inverse
    // latitude precision for valid points immediately inside the horizon.
    const double cos_c_squared = fma(-cx, cx, fma(-cy, cy, 1.0));
    const double cos_c = sqrt(fmax(0.0, cos_c_squared));
    phi_argument = fma(cos_c, p.sin_phi0, cy * p.cos_phi0);
    const double lam_denominator =
        fma(cos_c, p.cos_phi0, -cy * p.sin_phi0);
    pole_horizontal_squared = fma(cx, cx, lam_denominator * lam_denominator);
    lam = atan2(cx, lam_denominator);
  } else if constexpr (Method == kGnomonicMethod) {
    const double norm_squared = fma(cx, cx, fma(cy, cy, 1.0));
    const double norm = sqrt(norm_squared);
    phi_argument = fma(cy, p.cos_phi0, p.sin_phi0) / norm;
    const double lam_denominator = fma(-cy, p.sin_phi0, p.cos_phi0);
    pole_horizontal_squared = fma(cx, cx, lam_denominator * lam_denominator);
    pole_scale_squared = norm_squared;
    lam = atan2(cx, lam_denominator);
  } else {
    // A spherical AEQD has a unique inverse only below rho=pi; qualification
    // retains the closed disk ending at the explicit antipodal margin. This
    // also prevents the periodic radii accepted by the upstream kernel.
    const double rho = sqrt(center_rho_squared);
    if constexpr (PolarOrigin != 0) {
      // At an exact spherical pole, AEQD reduces to a radial latitude and one
      // atan2. This is algebraically identical to the general formula, while
      // avoiding sincos, asin, and division on every valid row. The center was
      // handled above; between it and 0.18 degrees the inverse-pole exclusion
      // is exactly rho >= 0.18 degrees over the qualified radial domain.
      if (rho < kAeqdMinimumPolarRho) return RowResult::kOutsideLimits;
      const double phi = static_cast<double>(PolarOrigin) * (0.5 * kPi - rho);
      const double lam = atan2(cx, -static_cast<double>(PolarOrigin) * cy);
      return finish_geographic<CanonicalProfile>(lam, phi, p, out_lon,
                                                  out_lat);
    }
    double sin_c, cos_c;
    sincos(rho, &sin_c, &cos_c);
    const double safe_rho = fmax(rho, 1.0e-30);
    const double radial_y = cy * sin_c;
    phi_argument = fma(cos_c, p.sin_phi0,
                       radial_y * p.cos_phi0 / safe_rho);
    const double lam_numerator = cx * sin_c;
    const double lam_denominator =
        fma(safe_rho * cos_c, p.cos_phi0, -radial_y * p.sin_phi0);
    if constexpr (!CanonicalProfile) {
      pole_horizontal_squared =
          fma(lam_numerator, lam_numerator,
              lam_denominator * lam_denominator);
      pole_scale_squared = safe_rho * safe_rho;
    }
    lam = atan2(lam_numerator, lam_denominator);
    // Avoid a divergent center shortcut on corpora which mix the natural
    // origin with general rows. The full spherical evaluation above is safe
    // at rho=0; these selections retain the contracted coincidence disk.
    phi_argument = at_center ? p.sin_phi0 : phi_argument;
    lam = at_center ? 0.0 : lam;
    if constexpr (!CanonicalProfile) {
      pole_horizontal_squared = at_center ? 1.0 : pole_horizontal_squared;
      pole_scale_squared = at_center ? 1.0 : pole_scale_squared;
    }
  }

  if constexpr (!CanonicalProfile) {
    if (!isfinite(phi_argument) || !isfinite(lam)) {
      return RowResult::kNumericalFailure;
    }
  }
  // The pole exclusions are cugeo-proj's: PROJ inverts those rows.
  if constexpr (Method == kAzimuthalEquidistantMethod && CanonicalProfile) {
    if (fabs(phi_argument) > kAeqdMaximumAbsSinPhi) {
      return RowResult::kOutsideLimits;
    }
  } else {
    if (pole_horizontal_squared <
        p.inverse_min_cos_phi_squared * pole_scale_squared) {
      return RowResult::kOutsideLimits;
    }
  }
  double clamped_phi_argument;
  if constexpr (CanonicalProfile) {
    // Finite input, validated parameters, and the method-specific radial
    // bounds above make both values finite. Only roundoff at the unit interval
    // remains, so clamp it directly on this prepared fast path.
    clamped_phi_argument = fmin(1.0, fmax(-1.0, phi_argument));
  } else if (!checked_unit_argument(phi_argument, &clamped_phi_argument)) {
    return RowResult::kNumericalFailure;
  }
  const double phi = asin(clamped_phi_argument);
  if constexpr (!CanonicalProfile) {
    if (!isfinite(phi)) return RowResult::kNumericalFailure;
  }
  return finish_geographic<CanonicalProfile>(lam, phi, p, out_lon, out_lat);
}

template <uint32_t Method, uint32_t Direction, bool CanonicalProfile = false,
          int PolarOrigin = 0>
__global__ __launch_bounds__(kThreads) void azimuthal_kernel(
    cugeo_proj_device_io io, AzimuthalParameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;

  // Load both ordinates before either store for exact in-place x/y layouts.
  // Partial overlap remains an ABI validation error in the shared dispatcher.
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
      result = inverse_row<Method, CanonicalProfile, PolarOrigin>(
          first, second, parameters, &out_first, &out_second);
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

// The ABI validator has already proved bounds and overlap. Keep the generic
// descriptor kernel for strided/nullable buffers, while giving the common
// no-validity SoA shape direct indexing. Both ordinates are loaded before any
// store so exact in-place execution remains safe.
template <uint32_t Method, uint32_t Direction, bool CanonicalProfile = false,
          int PolarOrigin = 0>
__global__ __launch_bounds__(kThreads) void azimuthal_contiguous_kernel(
    const double* input_x, const double* input_y, double* output_x,
    double* output_y, uint8_t* statuses, size_t count,
    AzimuthalParameters parameters) {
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
      result = inverse_row<Method, CanonicalProfile, PolarOrigin>(
          first, second, parameters, &out_first, &out_second);
    }
    status = static_cast<uint8_t>(result);
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    out_first = NAN;
    out_second = NAN;
  }
  output_x[row] = out_first;
  output_y[row] = out_second;
  statuses[row] = status;
}

// The registered equatorial and oblique AEQD profiles have no dynamic device
// parameters. Keeping those constants in the instruction stream trims the
// launch payload and exposes the fixed origin arithmetic to ptxas. The general
// kernel remains authoritative for nullable, strided, and custom layouts.
template <uint32_t Direction, bool Oblique>
__global__ __launch_bounds__(kThreads) void exact_aeqd_contiguous_kernel(
    const double* input_x, const double* input_y, double* output_x,
    double* output_y, uint8_t* statuses, size_t count) {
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
      result = exact_aeqd_forward<Oblique>(first, second, &out_first,
                                           &out_second);
    } else {
      result = exact_aeqd_inverse<Oblique>(first, second, &out_first,
                                           &out_second);
    }
    status = static_cast<uint8_t>(result);
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    out_first = NAN;
    out_second = NAN;
  }
  output_x[row] = out_first;
  output_y[row] = out_second;
  statuses[row] = status;
}

template <uint32_t Direction, bool Oblique>
__global__ __launch_bounds__(kThreads) void exact_aeqd_descriptor_kernel(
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
  } else if constexpr (Direction == 1) {
    status = static_cast<uint8_t>(exact_aeqd_forward<Oblique>(
        first, second, &out_first, &out_second));
  } else {
    status = static_cast<uint8_t>(exact_aeqd_inverse<Oblique>(
        first, second, &out_first, &out_second));
  }
  if (status != CUGEO_PROJ_ROW_OK) out_first = out_second = NAN;
  cugeo_proj_store64(io.out_x, row, out_first);
  cugeo_proj_store64(io.out_y, row, out_second);
  cugeo_proj_status_at(io.status, row, status);
}

__host__ bool contiguous_without_validity(const cugeo_proj_device_io& io) {
  return !io.has_input_validity && !io.has_output_validity &&
         io.x.stride_bytes == sizeof(double) &&
         io.y.stride_bytes == sizeof(double) &&
         io.out_x.stride_bytes == sizeof(double) &&
         io.out_y.stride_bytes == sizeof(double) &&
         io.status.stride_bytes == sizeof(uint8_t);
}

template <uint32_t Direction, bool Oblique>
cudaError_t launch_exact_aeqd(cugeo_proj_device_io io, unsigned blocks,
                              cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (!contiguous_without_validity(io)) {
    exact_aeqd_descriptor_kernel<Direction, Oblique>
        <<<blocks, kThreads, 0, stream>>>(io);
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
  auto* statuses = io.status.data + io.status.offset_bytes;
  exact_aeqd_contiguous_kernel<Direction, Oblique>
      <<<blocks, kThreads, 0, stream>>>(input_x, input_y, output_x, output_y,
                                       statuses, io.x.count);
  return cugeo_proj_cuda_launch_result();
}

template <uint32_t Method, uint32_t Direction, bool CanonicalProfile = false,
          int PolarOrigin = 0>
cudaError_t launch_projection(cugeo_proj_device_io io,
                              const AzimuthalParameters& parameters,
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
    auto* statuses = io.status.data + io.status.offset_bytes;
    azimuthal_contiguous_kernel<Method, Direction, CanonicalProfile,
                                PolarOrigin>
        <<<blocks, kThreads, 0, stream>>>(
            input_x, input_y, output_x, output_y, statuses, io.x.count,
            parameters);
  } else {
    azimuthal_kernel<Method, Direction, CanonicalProfile, PolarOrigin>
        <<<blocks, kThreads, 0, stream>>>(io, parameters);
  }
  return cugeo_proj_cuda_launch_result();
}

template <uint32_t Method>
cudaError_t launch_method(cugeo_proj_device_io io,
                          const AzimuthalParameters& parameters,
                          uint32_t direction, bool canonical_profile,
                          unsigned blocks, cudaStream_t stream) {
  if (direction == 1) {
    return launch_projection<Method, 1>(io, parameters, blocks, stream);
  }
  if constexpr (Method == kAzimuthalEquidistantMethod) {
    if (parameters.sin_phi0 == 1.0 && parameters.cos_phi0 == 0.0) {
      if (canonical_profile) {
        return launch_projection<Method, 2, true, 1>(io, parameters, blocks,
                                                     stream);
      }
      return launch_projection<Method, 2, false, 1>(io, parameters, blocks,
                                                    stream);
    }
    if (parameters.sin_phi0 == -1.0 && parameters.cos_phi0 == 0.0) {
      if (canonical_profile) {
        return launch_projection<Method, 2, true, -1>(io, parameters, blocks,
                                                      stream);
      }
      return launch_projection<Method, 2, false, -1>(io, parameters, blocks,
                                                     stream);
    }
  }
  if (canonical_profile) {
    return launch_projection<Method, 2, true>(io, parameters, blocks, stream);
  }
  return launch_projection<Method, 2>(io, parameters, blocks, stream);
}

cudaError_t launch_selected(cugeo_proj_device_io io,
                            const AzimuthalParameters& parameters,
                            uint32_t method, uint32_t variant,
                            uint32_t direction,
                            unsigned blocks, cudaStream_t stream) {
  // Resolve a full-world profile whose projected rectangle contains the
  // method's complete qualified radial image once on the host. The specialized
  // inverse kernel omits redundant per-row rectangle and geographic-profile
  // branches; clipped/custom profiles retain the complete general path.
  if (method != kOrthographicMethod && method != kGnomonicMethod &&
      method != kAzimuthalEquidistantMethod) {
    return cudaErrorInvalidValue;
  }
  const double image_radius = parameters.a * parameters.inverse_max_rho;
  const bool contains_full_image =
      finite(image_radius) &&
      parameters.inverse_x_min <= parameters.x0 - image_radius &&
      parameters.inverse_x_max >= parameters.x0 + image_radius &&
      parameters.inverse_y_min <= parameters.y0 - image_radius &&
      parameters.inverse_y_max >= parameters.y0 + image_radius;
  const bool canonical_profile =
      contains_full_image &&
      parameters.forward_lon_min == -180.0 &&
      parameters.forward_lon_max == 180.0 &&
      parameters.forward_lat_min == -90.0 &&
      parameters.forward_lat_max == 90.0;
  if (method == kAzimuthalEquidistantMethod) {
    if (direction == 2 &&
        variant ==
            CUGEO_PROJ_CUDA_VARIANT_AZIMUTHAL_EQUIDISTANT_PROFILE_EQUATORIAL_AUTHALIC_SPHERE) {
      return launch_exact_aeqd<2, false>(io, blocks, stream);
    }
    if (variant ==
        CUGEO_PROJ_CUDA_VARIANT_AZIMUTHAL_EQUIDISTANT_PROFILE_OBLIQUE_AUTHALIC_SPHERE) {
      return direction == 1 ? launch_exact_aeqd<1, true>(io, blocks, stream)
                            : launch_exact_aeqd<2, true>(io, blocks, stream);
    }
  }
  switch (method) {
    case kOrthographicMethod:
      return launch_method<kOrthographicMethod>(
          io, parameters, direction, canonical_profile, blocks, stream);
    case kGnomonicMethod:
      return launch_method<kGnomonicMethod>(
          io, parameters, direction, canonical_profile, blocks, stream);
    case kAzimuthalEquidistantMethod:
      return launch_method<kAzimuthalEquidistantMethod>(
          io, parameters, direction, canonical_profile, blocks, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

AzimuthalParameters load_parameters(const cugeo_proj_cuda_plan& plan) {
  const double* values = plan.parameters;
  return AzimuthalParameters{
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_RADIUS_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_SINE_ORIGIN_LATITUDE],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_COSINE_ORIGIN_LATITUDE],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_CENTRAL_MERIDIAN_RADIANS],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_FALSE_EASTING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_FALSE_NORTHING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_FORWARD_LONGITUDE_MIN_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_FORWARD_LONGITUDE_MAX_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_FORWARD_LATITUDE_MIN_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_FORWARD_LATITUDE_MAX_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_INVERSE_X_MIN_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_INVERSE_X_MAX_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_INVERSE_Y_MIN_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_INVERSE_Y_MAX_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_ECCENTRICITY_SQUARED],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_INVERSE_RADIUS],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_FORWARD_MINIMUM_COSINE_C],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_INVERSE_MINIMUM_COSINE_LATITUDE_SQUARED],
      values[CUGEO_PROJ_CUDA_SLOT_AZIMUTHAL_INVERSE_MAXIMUM_NORMALIZED_RADIUS],
  };
}

}  // namespace

// Accepts a plan whose header, parameters and variant the azimuthal launch
// can run; returns cudaErrorInvalidValue otherwise.
extern "C" cudaError_t cugeo_proj_validate_azimuthal(const cugeo_proj_cuda_plan* plan) {
  if (plan == nullptr || plan->argument_layout_version != CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION ||
      (plan->direction != 1 && plan->direction != 2)) {
    return cudaErrorInvalidValue;
  }

  const AzimuthalParameters parameters = load_parameters(*plan);
  if (!valid_parameters(parameters, plan->method)) {
    return cudaErrorInvalidValue;
  }
  if ((plan->method == kAzimuthalEquidistantMethod &&
       plan->variant >
           CUGEO_PROJ_CUDA_VARIANT_AZIMUTHAL_EQUIDISTANT_PROFILE_SOUTH_POLAR_AUTHALIC_SPHERE) ||
      (plan->method != kAzimuthalEquidistantMethod &&
       plan->variant !=
           CUGEO_PROJ_CUDA_VARIANT_AZIMUTHAL_EQUIDISTANT_PROFILE_GENERIC)) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

extern "C" cudaError_t cugeo_proj_launch_azimuthal(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream) {
  const AzimuthalParameters parameters = load_parameters(*plan);
  if (io.x.count == 0) return cudaSuccess;

  const size_t block_count =
      io.x.count / kThreads + (io.x.count % kThreads != 0);
  if (block_count > static_cast<size_t>(INT_MAX)) {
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
    if (validity_block_count > static_cast<size_t>(INT_MAX)) {
      return cudaErrorInvalidConfiguration;
    }
    validity_blocks = static_cast<unsigned>(validity_block_count);
  }

  cudaError_t result = launch_selected(io, parameters, plan->method,
                                       plan->variant, plan->direction, blocks,
                                       stream);
  if (result != cudaSuccess) return result;

  if (io.has_output_validity) {
    CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
    cugeo_proj_validity_kernel<<<validity_blocks, kThreads, 0, stream>>>(io);
    result = cugeo_proj_cuda_launch_result();
  }
  return result;
}
